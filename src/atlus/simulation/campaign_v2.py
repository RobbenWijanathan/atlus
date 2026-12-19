"""Run the frozen inbound matrix. Publish a cell only after checking the raw outputs."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
from subprocess import TimeoutExpired
import uuid

from filelock import FileLock
import numpy as np
import scipy
import shapely

from atlus.data import file_hash, write_json
from .acquire_v2 import OUT, manifest, name, panel
from .audit_v2 import audit, confirm_regeneration, require
from .demand_v2 import requests
from .geometry import ROOT, table
from .graph_v2 import from_catalog
from .net_v2 import convert
from .plan_inbound_v2 import REPORT, SPLIT, design, read, token, verify
from .policy_v2 import realize
from .prepare_v2 import write_routes
from .replay_v2 import locate
from .routing_v2 import assign, Bank, RouteLedger
from .sumo_v2 import arguments, simulate
from .tiles import catalog
from .warnings_v2 import body, extract

BASE = ROOT / "inbound_v2_01"
MATRIX = REPORT / "ann_inbound_v2_plan.csv"
RAW = (
    "requests.csv",
    "routes.xml",
    "drivers.xml",
    "sensors.xml",
    "base.net.xml",
    "stats.xml",
    "summary.xml",
    "trips.xml",
    "links.xml.gz",
    "outcomes.csv",
)
FROZEN = {
    "ann_inbound_v2_plan.csv": "16fadeaa19f689c50e14223a5aa8e604a229400d046389294bf870b91e116033",
    "ann_split_v1.csv": "2ca58a36f1bbb8328db5f8f26cfda17dbfaf09c8067c5474a45753452f7eebe2",
    "ann_v2_overlaps.csv": "4fc9a4f48a75262deee8626dabe931a4ddcd41ab6ecefb067da8c518a2d88b33",
    "ann_v2_equivalence.csv": "d196d68974fc3abf1ec23eb69df9d6ef8a6dd9e4956ade11979fc281f7c28106",
}


def evidence():
    for filename, digest in FROZEN.items():
        require(file_hash(REPORT / filename) == digest, "Changed prerequisite " + filename)
    plan = list(design(read(SPLIT)))
    verify(plan)
    require([{k: str(v) for k, v in c.items()} for c in plan] == read(MATRIX), "Plan mismatch")
    prior = {name(c) for c in panel()}
    require(prior <= {name(c) for c in plan}, "Foreign panel")
    config = manifest()
    config["cells"] = plan
    for module in (
        "audit_v2",
        "warnings_v2",
        "campaign_v2",
        "assess_inbound",
        "replay_v2",
        "tiles",
    ):
        config["files"][module] = file_hash(Path(__file__).with_name(module + ".py"))
    config["inputs"] = {
        **FROZEN,
        **{k: file_hash(REPORT / k) for k in ("ann_v2.md", "ann_v2_sentinel_runs.csv")},
    }
    config["runtime"] = [
        np.__version__,
        scipy.__version__,
        shapely.__version__,
        shapely.geos_version_string,
    ]
    config["options"] = arguments(1)
    config["score"] = "scheduled-inclusive-v2-40-4x-7200"
    return config


def validate_files(folder, hashes):
    require(set(hashes) == set(RAW), "Incomplete evidence")
    for key, digest in hashes.items():
        require(file_hash(folder / key) == digest, "Changed output " + key)


def network(city, graph, policy):
    target = city / ("network-" + policy.code)
    if not target.exists():
        tmp = city / ("compile-" + uuid.uuid4().hex)
        perf, _ = convert(graph, policy, tmp)
        write_json(
            tmp / "conversion.json",
            dict(
                graph=graph.digest,
                code=policy.code,
                stats=perf,
                sha256=file_hash(tmp / "base.net.xml"),
            ),
        )
        tmp.rename(target)
    data = json.loads((target / "conversion.json").read_bytes())
    require(
        (data["graph"], data["code"], data["sha256"])
        == (graph.digest, policy.code, file_hash(target / "base.net.xml")),
        "Stale network",
    )
    extract(target)
    return target


def prefix(graph, bank, ledger, n):
    return Bank(graph.digest, bank.trips[:n]), RouteLedger(graph.digest, ledger.routes[:n])


def execute(root, job, graph, policy, net, bank, paths, checks, prior, protocol):
    final = root / name(job)
    inherited = name(job) in prior
    if final.exists():
        previous = json.loads((final / "verified.json").read_bytes())
        require(
            previous["cell"] == job
            and previous["protocol"] == protocol
            and previous["inherited"] == inherited,
            "Resume identity",
        )
        source = locate(job) if inherited else final
        validate_files(source, previous["hashes"])
        confirm_regeneration(source, graph, job, bank, checks)
        recovered = inherited and not (source / "run.json").exists()
        record, _, _, profile, _ = audit(source, job, graph, recovered)
        require(
            previous["record"] == record and previous["profile"] == profile, "Resume record changed"
        )
        return source, previous
    for attempt in range(2):
        tmp = final.parent / ("attempt-" + uuid.uuid4().hex)
        tmp.mkdir()
        write_json(tmp / "started.json", dict(cell=job, protocol=protocol))
        try:
            if inherited:
                source = locate(job)
                original = json.loads((source / "verified.json").read_bytes())
                require(
                    all(original["record"][k] == v for k, v in job.items()), "Original identity"
                )
                validate_files(source, original["hashes"])
                require(
                    body(source / "base.net.xml") == body(net / "base.net.xml"), "Changed network"
                )
            else:
                source = tmp
                shutil.copyfile(net / "base.net.xml", tmp / "base.net.xml")
                mask = policy.movement_mask
                if mask not in paths:
                    paths[mask] = assign(graph, mask, bank)
                write_routes(graph, policy, *prefix(graph, bank, paths[mask], job["load"]), tmp)
                simulate(tmp, job)
            confirm_regeneration(source, graph, job, bank, checks)
            recovered = inherited and not (source / "run.json").exists()
            record, _, _, profile, _ = audit(source, job, graph, recovered)
            hashes = {k: file_hash(source / k) for k in RAW}
            result = dict(
                cell=job,
                protocol=protocol,
                inherited=inherited,
                hashes=hashes,
                record=record,
                profile=profile,
            )
            write_json(tmp / "verified.json", result)
            tmp.rename(final)
            return (source if inherited else final), result
        except Exception as exc:
            write_json(tmp / "failure.json", dict(cell=job, reason=repr(exc)))
            if attempt or not isinstance(exc, (TimeoutExpired, PermissionError)):
                raise


def city_task(root, row, cells, digest, protocol):
    city = root / row["city_id"]
    city.mkdir(exist_ok=True)
    with FileLock(str(city / "build.lock"), timeout=0):
        graph = from_catalog(row)
        require(graph.digest == digest, "Changed canonical graph")
        prior = {name(c) for c in panel()}
        nets = {}
        for bank_id in sorted({c["bank"] for c in cells}):
            group = [c for c in cells if c["bank"] == bank_id]
            bank = requests(graph, "inbound", group[0]["request_seed"])
            paths, checks = {}, {}
            for job in sorted(group, key=lambda c: (name(c) not in prior, token("order", name(c)))):
                code = job["policy"]
                policy = realize(graph, code)
                if code not in nets:
                    nets[code] = network(city, graph, policy)
                execute(root, job, graph, policy, nets[code], bank, paths, checks, prior, protocol)
        # All rows were regenerated from the same bank and mask per bank. Compare
        # the actual files for common prefixes and cross-engine route identity.
        check_pairs(root, cells)
        write_json(city / "complete.json", dict(protocol=protocol, verified=len(cells)))
        return row["city_id"], len(cells)


def check_pairs(root, cells):
    import xml.etree.ElementTree as ET

    requests_by_id, drivers, routes = {}, {}, {}
    for job in cells:
        folder = root / name(job)
        data = json.loads((folder / "verified.json").read_bytes())
        source = locate(job) if data["inherited"] else folder
        for row in read(source / "requests.csv"):
            key = job["bank"], row["id"]
            pair = tuple(
                row[k] for k in ("scheduled", "distance", "edge_from", "edge_to", "from_m", "to_m")
            )
            require(requests_by_id.setdefault(key, pair) == pair, "Unpaired endpoints")
            identity = key, job["policy"][2]
            require(
                routes.setdefault(identity, row["status"]) == row["status"], "Unpaired feasibility"
            )
        for v in ET.parse(source / "drivers.xml").iter("vehicle"):
            key = job["bank"], v.get("id")
            path = v.get("departPos"), v.get("arrivalPos"), v.find("route").get("edges")
            require(
                routes.setdefault((key, job["policy"][2], "route"), path) == path, "Unpaired routes"
            )
            require(
                drivers.setdefault((key, job["engine"]), v.get("speedFactor"))
                == v.get("speedFactor"),
                "Unpaired speed",
            )


def progress(root, export=False):
    protocol = file_hash(root / "design.json")
    cells = json.loads((root / "design.json").read_bytes())["cells"]
    rows, series = [], []
    completed = set()
    for c in cells:
        entry = root / name(c) / "verified.json"
        if not entry.exists():
            continue
        item = json.loads(entry.read_bytes())
        require(item["cell"] == c and item["protocol"] == protocol, "Foreign outcome")
        rows.append(dict(**item["record"], inherited=int(item["inherited"])))
        completed.add(c["city_id"])
        if export:
            series.extend(dict(cell=name(c), **p) for p in item["profile"])
    print(
        len(rows),
        "of",
        len(cells),
        "verified,",
        sum(r["inherited"] for r in rows),
        "reused,",
        len(completed),
        "maps started yielding results,",
        len(list(root.glob("*/complete.json"))),
        "complete,",
        len(list(root.glob("*/attempt-*/failure.json"))),
        "failed attempts",
        flush=True,
    )
    if export:
        require(
            len(rows) == len(cells) and len(list(root.glob("*/complete.json"))) == 102,
            "Incomplete matrix",
        )
        table(REPORT / "ann_inbound_v2_runs.csv", rows)
        table(REPORT / "ann_inbound_v2_profile.csv", series)


def run(root, workers):
    require(1 <= workers <= 8, "Expected one to eight CPU workers")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    config = evidence()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "acquisition.lock"), timeout=0):
        path = root / "design.json"
        if path.exists():
            require(config == json.loads(path.read_bytes()), "Changed campaign protocol")
        else:
            write_json(path, config)
        protocol = file_hash(path)
        groups = defaultdict(list)
        for c in config["cells"]:
            groups[c["city_id"]].append(c)
        graphs = {r["city_id"]: r for r in read(REPORT / "ann_v2_equivalence.csv")}
        sources = {r["city_id"]: r for r in catalog()}
        # Interleave size quartiles to avoid simultaneous peak memory demands.
        ranked = sorted(groups, key=lambda k: (int(graphs[k]["roads"]), k))
        bands = [
            sorted(
                ranked[i * len(ranked) // 4 : (i + 1) * len(ranked) // 4],
                key=lambda k: token("size", k),
            )
            for i in range(4)
        ]
        order = [
            band[i]
            for i in range(max(map(len, bands)))
            for band in reversed(bands)
            if i < len(band)
        ]
        require(shutil.disk_usage(root).free > 120 * 1024**3, "Insufficient storage reserve")
        print("Frozen", protocol, len(order), "maps", workers, "workers", flush=True)
        with ProcessPoolExecutor(workers) as pool:
            futures = {
                pool.submit(city_task, root, sources[k], groups[k], graphs[k]["graph"], protocol): k
                for k in order
            }
            errors = {}
            for f in as_completed(futures):
                try:
                    print(*f.result(), flush=True)
                except Exception as exc:
                    errors[futures[f]] = repr(exc)
                    write_json(root / "errors.json", errors)
                    print(futures[f], repr(exc), flush=True)
        write_json(root / "errors.json", errors)
        require(not errors, "Unresolved cities")
        progress(root, export=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=BASE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        progress(args.output)
    else:
        run(args.output, args.workers)
