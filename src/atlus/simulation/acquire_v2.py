"""Matched v2 sentinel acquisition. No automatic expansion beyond the named panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import uuid

from atlus.data import file_hash, write_json
from .demand_v2 import requests
from .experiment import binary
from .geometry import ROOT
from .graph_v2 import from_catalog
from .net_v2 import convert
from .plan_inbound_v2 import POLICIES, SPLIT, design, read
from .policy_v2 import realize
from .prepare_v2 import write_routes
from .routing_v2 import assign, Bank, RouteLedger
from .sumo_v2 import simulate
from .tiles import catalog

OUT = ROOT / "v2_sentinel_01"
MAPS = ("sarajevo", "leeds", "sacramento", "fresno", "auckland", "campinas", "hanover", "istanbul")


def panel():
    selected = []
    for c in design(read(SPLIT)):
        city = c["city_id"].split("__")[0]
        if city not in MAPS or (c["bank"], c["engine"]) != (1, 1):
            continue
        choices = ["LFA", "PFA", "SFA"]
        if city in ("leeds", "sarajevo"):
            choices.extend(p for p in POLICIES if p not in choices)
        if city in ("hanover", "istanbul"):
            choices.append("PFR")
        if (
            c["load"] == 4000
            and c["policy"] in choices
            or city in ("leeds", "sarajevo")
            and c["load"] == 1000
            and c["policy"] in ("PFA", "SFA")
        ):
            selected.append(c)
    if len(selected) != 42 or len({c["city_id"] for c in selected}) != 8:
        raise ValueError("Panel membership changed")
    return selected


def manifest():
    names = (
        "graph_v2",
        "policy_v2",
        "demand_v2",
        "routing_v2",
        "net_v2",
        "prepare_v2",
        "sumo_v2",
        "acquire_v2",
        "plan_inbound_v2",
        "geometry",
        "experiment",
    )
    return dict(
        cells=panel(),
        split=file_hash(SPLIT),
        files={n: file_hash(Path(__file__).with_name(n + ".py")) for n in names},
        binaries={n: file_hash(binary(n)) for n in ("sumo", "netconvert")},
    )


def name(c):
    return "{city_id}/{policy}_q{load}_b{bank}_s{engine}".format(**c)


def acquire(row, cells, out):
    graph = from_catalog(row)
    bank = requests(graph, "inbound", cells[0]["request_seed"])
    city = out / row["city_id"]
    city.mkdir(exist_ok=True)
    write_json(city / "graph_meta.json", dict(source=row["graph_sha256"], graph=graph.digest))
    paths, networks = {}, {}
    for c in cells:
        final = out / name(c)
        if final.exists():
            if json.loads((final / "run.json").read_bytes())["cell"] != c:
                raise ValueError("Resume identity mismatch")
            continue
        tmp = city / ("attempt-" + uuid.uuid4().hex)
        tmp.mkdir()
        try:
            policy = realize(graph, c["policy"])
            mask = policy.movement_mask
            if mask not in paths:
                paths[mask] = assign(graph, mask, bank)
            if policy.code not in networks:
                folder = city / ("network-" + policy.code)
                if not folder.exists():
                    building = city / ("compile-" + uuid.uuid4().hex)
                    stats, _ = convert(graph, policy, building)
                    write_json(
                        building / "conversion.json",
                        dict(
                            graph=graph.digest,
                            code=policy.code,
                            sha256=file_hash(building / "base.net.xml"),
                            stats=stats,
                        ),
                    )
                    building.rename(folder)
                meta = json.loads((folder / "conversion.json").read_bytes())
                if (meta["graph"], meta["code"], meta["sha256"]) != (
                    graph.digest,
                    policy.code,
                    file_hash(folder / "base.net.xml"),
                ):
                    raise ValueError("Cached network changed")
                networks[policy.code] = folder
            shutil.copyfile(networks[policy.code] / "base.net.xml", tmp / "base.net.xml")
            n = c["load"]
            write_routes(
                graph,
                policy,
                Bank(graph.digest, bank.trips[:n]),
                RouteLedger(graph.digest, paths[mask].routes[:n]),
                tmp,
            )
            simulate(tmp, c)
            tmp.rename(final)
            print(name(c), flush=True)
        except Exception as exc:
            write_json(tmp / "failure.json", dict(cell=c, error=repr(exc)))
    return sum((out / name(c) / "run.json").is_file() for c in cells)


def launch(out, workers):
    plan = manifest()
    if out.exists():
        if json.loads((out / "design.json").read_bytes()) != plan:
            raise ValueError("Changed experiment. Use another output directory.")
    else:
        out.mkdir(parents=True)
        write_json(out / "design.json", plan)
    rows = {r["city_id"]: r for r in catalog()}
    groups = {}
    for c in plan["cells"]:
        groups.setdefault(c["city_id"], []).append(c)
    count = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = [
            pool.submit(
                acquire,
                rows[k],
                sorted(
                    v,
                    key=lambda c: (
                        c["load"],
                        ("LFA", "PFA", "SFA", "PFR", "SFR", "PHA", "SHR", "SHA", "PHR").index(
                            c["policy"]
                        ),
                    ),
                ),
                out,
            )
            for k, v in groups.items()
        ]
        for f in as_completed(futures):
            count += f.result()
    print(count, "of", len(plan["cells"]), "produced, pending independent audit")
    if count != len(plan["cells"]):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    launch(args.output, args.workers)
