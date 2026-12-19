"""Real street development transfer. One fixed selection, with no confirmation labels."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import networkx as nx
import numpy as np
import osmium

from .graph_v2 import Link, Drawing, Frame, compile_graph
from .r4_3e_streets import MAJOR, EXTRA, indexed, read, direction
from .r4_3d_run import (
    source,
    specification,
    sha,
    REPORT,
    digest,
    load,
    simulate,
    audit,
    Domain,
    sample,
    settings,
)
from .r4_3d_review import quarantined
from .r4_infrastructure import scenarios
from .r4b_features import compile_inputs

ROOT = Path("dataset/outputs/r4d")
LOADS = (125, 2000)
WIDTHS = (2.5, 5.0)
SEEDS = (4200101, 4200102)


def freeze(path, data):
    raw = json.dumps(data, sort_keys=True, indent=2)
    if path.exists() and path.read_text() != raw:
        raise ValueError("Refusing drift " + str(path))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(raw)
    tmp.replace(path)


def select(rows, source, catalog):
    blocked = {
        x["sha256"]
        for x in rows
        if source[x["city"]]["role"] != "development" or int(source[x["city"]]["quarantine_group"])
    }
    hashes, groups = set(), set()
    for x in sorted(rows, key=lambda x: x["city"]):
        city = x["city"]
        r = source[city]
        group = r["r4_group"]
        reason = ""
        if x["sha256"] in blocked:
            reason = "protected or quarantined"
        elif r["boundary"] != "candidate":
            reason = "boundary review"
        elif x["sha256"] in hashes or group in groups:
            reason = "duplicate"
        else:
            hashes.add(x["sha256"])
            groups.add(group)
        yield dict(
            city=city,
            path=x["path"],
            sha=x["sha256"],
            group=group,
            exclude=reason,
            center=[float(catalog[city][k]) for k in ("longitude", "latitude")],
            bounds=[float(r[k]) for k in ("west", "south", "east", "north")],
        )


def roads(row):
    center = np.array(row["center"])
    scale = np.array([111320 * np.cos(np.deg2rad(center[1])), 111320])
    path = Path(row["path"])
    if sha(path) != row["sha"]:
        raise ValueError("Source drift")
    ways = osmium.FileProcessor(str(path)).with_locations("sparse_mem_array")
    for w in ways.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)):
        t = w.tags
        if t.get("highway") not in MAJOR | EXTRA or any(
            t.get(k) in ("no", "private")
            for k in ("access", "vehicle", "motor_vehicle", "motorcar")
        ):
            continue
        kind = direction(t)
        if kind == "unknown":
            continue
        xy = [(n.ref, n.lon, n.lat) for n in w.nodes]
        if len(xy) < 2:
            continue
        points = (np.array([a[1:] for a in xy]) - center) * scale
        inside = np.abs(points).max(1) <= max(WIDTHS) * 500
        for i in np.flatnonzero(inside[:-1] & inside[1:]):
            u, v = xy[i][0], xy[i + 1][0]
            a, b = tuple(points[i]), tuple(points[i + 1])
            if u == v or a == b:
                continue
            if kind != "reverse":
                yield Link(str(u), str(v), (a, b))
            if kind in ("both", "default", "reverse"):
                yield Link(str(v), str(u), (b, a))


def connected(links, km):
    chosen = [e for e in links if max(abs(x) for p in e.points for x in p) <= km * 500]
    net = nx.DiGraph((e.u, e.v) for e in chosen)
    if not net:
        raise ValueError("Empty window")
    core = max(nx.strongly_connected_components(net), key=lambda s: (len(s), min(s)))
    selected = [e for e in chosen if e.u in core and e.v in core]
    if not selected:
        raise ValueError("No connected core")

    def length(edges):
        return sum(np.linalg.norm(np.subtract(*e.points)) for e in edges)

    g = compile_graph(Drawing(tuple(selected)), Frame(half_m=km * 500))
    return g, dict(
        nodes=len(g.nodes),
        arcs=len(g.arcs),
        raw_nodes=len(net),
        retained=float(length(selected) / length(chosen)),
        graph=g.digest,
    )


def run_window(row, links, km, folder, info):
    center = np.array(row["center"])
    scale = np.array([111320 * np.cos(np.deg2rad(center[1])), 111320])
    if np.min(abs((np.array(row["bounds"]).reshape(2, 2) - center) * scale)) < 500 * km:
        raise ValueError("Window exceeds source")
    g, details = connected(links, km)
    info.update(details)
    if len(g.arcs) > 7592:
        raise ValueError("Above training arc limit")
    scenario = next(scenarios(g))
    if scenario.rule != "PFA":
        raise ValueError("Unexpected control rule")
    spec = [dict(key=str(n), offered=n) for n in LOADS]
    # Prepare model inputs before running SUMO. This step does not read any labels.
    for key, data in compile_inputs(g, settings(scenario.policy), km, "inbound", 500, spec):
        file = folder / (key + ".npz")
        np.savez_compressed(
            file, **{k: v for k, v in data.items() if k not in ("utility", "codes")}
        )
        info["features"][key] = sha(file)
    for seed in SEEDS:
        for n in LOADS:
            params = specification(dict(km=km), scenario, "inbound", n, seed)
            path = folder / (params["key"] + ".zip")
            offers = sample(Domain.square(km), "inbound", seed, n)
            with TemporaryDirectory(dir=folder) as tmp:
                work = Path(tmp)
                if not path.exists():
                    simulate(params, scenario, offers, work).replace(path)
                result = load(path, params)
                if result["warnings"]:
                    quarantined(path, params, scenario, offers, work)
                else:
                    audit(path, params, scenario, offers, work)
                info["cases"].append(
                    dict(
                        load=n,
                        seed=seed,
                        points=result["points"],
                        completion=100 * result["counts"].get("arrived", 0) / n,
                        seconds=result["seconds"],
                        runtime=result["warnings"],
                        conversion=result["conversion_warnings"],
                        file=path.name,
                        sha=sha(path),
                    )
                )


def worker(row):
    links = None
    for km in WIDTHS:
        folder = ROOT / row["city"] / str(km)
        folder.mkdir(exist_ok=True, parents=True)
        final = folder / "record.json"
        if final.exists():
            continue
        info = dict(city=row["city"], km=km, features={}, cases=[])
        try:
            if links is None:
                links = list(roads(row))
            run_window(row, links, km, folder, info)
        except Exception as exc:
            info["error"] = type(exc).__name__ + " " + str(exc)[:320]
            (folder / "error.json").write_text(json.dumps(info))
        else:
            freeze(final, info)
        print(row["city"], km, info.get("error", "complete"), len(info["cases"]), flush=True)


def main():
    ROOT.mkdir(exist_ok=True)
    manifest = ROOT / "sources.json"
    if not manifest.exists():
        src = {r["city"]: r for r in read(REPORT / "r4_sources.csv")}
        freeze(
            manifest,
            list(
                select(read(REPORT / "r4_extracts.csv"), src, indexed("dataset/city_catalog.csv"))
            ),
        )
    selected = [r for r in json.loads(manifest.read_text()) if not r["exclude"]]
    freeze(
        ROOT / "protocol.json",
        dict(
            sources=sha(manifest),
            loads=LOADS,
            widths=WIDTHS,
            seeds=SEEDS,
            sumo=digest(source()),
            features=sha(Path(__file__).with_name("r4b_features.py")),
        ),
    )
    print("Development cities", len(selected), flush=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(worker, selected))


if __name__ == "__main__":
    main()
