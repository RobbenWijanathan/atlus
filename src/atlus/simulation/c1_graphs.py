"""Compile C1 metric drawings, preserve disconnected roads and separate score domains."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import time
import os
import pickle
import argparse
import numpy as np
import shapely as sh
from .c1_sources import ROOT, save, d
from .c1_plan import check, seed
from .r4_layouts import generate, Design
from .r4_demand import Domain
from .graph_v2 import compile_graph, Drawing, Frame, Link

CACHE = ROOT / "graphs"


def drawing(r):
    if r["kind"] == "synthetic":
        return generate(Design(**r["design"])), Domain.square(r["km"])
    file = ROOT / "sources" / (r["city"] + ".npz")
    if d.sha(file) != r["source"]:
        raise ValueError("Source changed")
    with np.load(file) as z:
        xy, ids, bits = z["xy"], z["ids"], z["flags"]
        poly = sh.from_wkb(bytes.fromhex(str(z["polygon"])))
    if r["kind"] == "full":
        # Whole urban polygon for requests, all covered intersecting segments for routing.
        sh.prepare(poly)
        keep = sh.intersects(poly, sh.linestrings(xy))
        domain = Domain(poly, (0.0, 0.0), "closed")
    else:
        xy -= r["center"]
        keep = np.max(abs(xy), axis=(1, 2)) <= r["km"] * 500
        domain = Domain.square(r["km"])
    links = []
    for (u, v), (a, b), flag in zip(ids[keep].tolist(), xy[keep].tolist(), bits[keep].tolist()):
        a, b = tuple(a), tuple(b)
        if flag & 1:
            links.append(Link(str(u), str(v), (a, b)))
        if flag & 2:
            links.append(Link(str(v), str(u), (b, a)))
    return Drawing(tuple(links)), domain


def paths(r):
    base = CACHE / r["id"]
    return base.with_suffix(".json"), base.with_suffix(".pkl")


def read_graph(r, meta):
    _, file = paths(r)
    if meta["row"] != r or d.sha(file) != meta["sha"]:
        raise ValueError("Graph receipt mismatch")
    # Only local, hash-checked build artifacts.
    with file.open("rb") as f:
        g, domain = pickle.load(f)
    if g.digest != meta["graph"] or abs(domain.km2 - r["area"]) > 1e-6:
        raise ValueError("Graph/domain drift")
    return g, domain


def compile_one(r):
    path, file = paths(r)
    if path.exists():
        meta = json.loads(path.read_bytes())
        if meta["row"] != r or (meta["ok"] and d.sha(file) != meta["sha"]):
            raise ValueError("Invalid existing graph cache")
        return meta
    start = time.monotonic()
    try:
        obj, domain = drawing(r)
        g = compile_graph(obj, Frame(half_m=500 * r["km"]))
        del obj
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump((g, domain), f, protocol=5)
        tmp.replace(file)
        meta = dict(
            ok=True,
            nodes=len(g.nodes),
            arcs=len(g.arcs),
            roads=len(g.roads),
            metres=sum(a.length for a in g.arcs),
            graph=g.digest,
            sha=d.sha(file),
        )
    except ValueError as e:
        meta = dict(ok=False, error=str(e))
    meta.update(row=r, seconds=time.monotonic() - start)
    save(path, meta)
    return meta


def size(r):
    if r["kind"] == "full":
        return r["area"] * 250
    return r["design"]["side"] ** 2 * 4 if "design" in r else r["area"] * 100


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--large", action="store_true")
    args = cli.parse_args()
    rows = json.loads((ROOT / "plan.json").read_bytes())
    check(rows)
    CACHE.mkdir(exist_ok=True)
    jobs = [r for r in rows if (size(r) > 60000) == args.large]
    jobs.sort(
        key=lambda r: (r["kind"] != "full", size(r) if r["kind"] == "full" else seed(r["id"]))
    )
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(compile_one, r) for r in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            m = f.result()
            if i % 25 == 0 or not m["ok"] or m["row"]["kind"] == "full" or i == len(jobs):
                print(i, len(jobs), m["row"]["id"], m.get("arcs"), m.get("error"), flush=True)


if __name__ == "__main__":
    main()
