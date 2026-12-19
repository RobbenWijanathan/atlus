"""Check representation invariance before any new traffic acquisition."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import cos, radians, sin
from pathlib import Path
import argparse
import json

import numpy as np

from .acquire_v2 import OUT, panel
from .geometry import table
from .graph_v2 import Drawing, Frame, Link, catalog_drawing, compile_graph
from .plan_inbound_v2 import POLICIES, REPORT, SPLIT, read, select
from .policy_v2 import realize
from .tiles import ROOT, catalog

CACHE = ROOT / "equivalence_v2"


def variants(drawing):
    """Alternate encodings of a catalog map. All supplied IDs are opaque."""
    names = {
        n: "id" + str(i)
        for i, n in enumerate(sorted({n for l in drawing.links for n in (l.u, l.v)}))
    }
    relabeled = tuple(replace(l, u=names[l.u], v=names[l.v]) for l in reversed(drawing.links))
    yield "reorder", Drawing(relabeled), Frame()
    frame = Frame((1247.25, -8321.75), 37.0)
    a = radians(frame.angle_deg)
    axes = np.array([[cos(a), sin(a)], [-sin(a), cos(a)]])
    moved = tuple(replace(l, points=l.points @ axes + frame.center) for l in relabeled)
    yield "rotate", Drawing(moved), frame
    refined = []
    for link in moved:
        xy = link.points
        pts = np.empty((len(xy) * 2 - 1, 2))
        pts[::2] = xy
        pts[1::2] = (xy[1:] + xy[:-1]) / 2
        refined.append(replace(link, points=pts))
    yield "subdivide", Drawing(tuple(refined)), frame


def compare(g, drawing, record):
    for key, alternate, frame in variants(drawing):
        h = compile_graph(alternate, frame)
        # Only the reference pose may differ. Include arc ordering and floats.
        record[key] = int(g == replace(h, frame=g.frame))
        if not record[key]:
            raise ValueError(f"{key} changed graph: {h.digest}")
    record["policies"] = sum(realize(g, k) == realize(h, k) for k in (*POLICIES, "LFA"))
    if record["policies"] != 9:
        raise ValueError("Controls changed")
    if record["city_id"] in {c["city_id"] for c in panel()}:
        from .audit_v2 import confirm_regeneration
        from .demand_v2 import requests
        from .net_v2 import audit_network
        from .replay_v2 import locate

        cells = [c for c in panel() if c["city_id"] == record["city_id"]]
        bank = requests(h, "inbound", cells[0]["request_seed"])
        cache = {}
        for cell in cells:
            source = locate(cell)
            confirm_regeneration(source, h, cell, bank, cache)
            audit_network(h, realize(h, cell["policy"]), source / "base.net.xml")
            record["matched_inputs"] += 1


def inspect(job):
    row, role, previous = job
    city = row["city_id"]
    record = dict(
        city_id=city,
        group=role["group"],
        role=role["role"],
        source=row["graph_sha256"],
        graph="",
        previous=previous,
        lon="",
        lat="",
        roads=0,
        reorder="",
        rotate="",
        subdivide="",
        policies=0,
        matched_inputs=0,
        error="",
    )
    try:
        drawing, center = catalog_drawing(row)
        g = compile_graph(drawing)
        record.update(graph=g.digest, roads=len(g.roads), lon=center[0], lat=center[1])
        points = np.array([pt for road in g.roads for pt in road.points])
        starts = np.cumsum([len(r.points) for r in g.roads])[:-1]
        keep = np.ones(len(points) - 1, bool)
        keep[starts - 1] = False
        np.savez(
            CACHE / (city + ".npz"), start=points[:-1][keep], end=points[1:][keep], digest=g.digest
        )
        if previous:
            compare(g, drawing, record)
    except Exception as e:
        record["error"] = repr(e)
    return record


def jobs():
    roles = {r["city_id"]: r for r in read(SPLIT)}
    previous = {r["city_id"]: r["graph"] for r in read(REPORT / "ann_v2_static.csv")}
    if set(previous) != {r["city_id"] for r in select(list(roles.values()))}:
        raise ValueError("Development block changed")
    return [(r, roles[r["city_id"]], previous.get(r["city_id"], "")) for r in catalog()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for r in pool.map(inspect, jobs(), chunksize=1):
            rows.append(r)
            if r["error"] or len(rows) % 50 == 0:
                print(len(rows), r["city_id"], r["error"], flush=True)
    table(REPORT / "ann_v2_equivalence.csv", rows)
    changed = [r["city_id"] for r in rows if r["previous"] and r["previous"] != r["graph"]]
    print(
        len(rows), "processed,", sum(r["matched_inputs"] for r in rows), "inputs, changed", changed
    )
    if changed or any(r["error"] for r in rows):
        raise SystemExit(1)
