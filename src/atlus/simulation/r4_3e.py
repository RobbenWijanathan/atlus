"""Matched scale, direction and edit cohorts, using 3D's frozen SUMO harness."""

import argparse
import csv
import io
import json
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from itertools import product
from math import sin, tau
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

import networkx as nx
from .r4_layouts import Design, generate, validate_geometry
from .graph_v2 import compile_graph, Frame
from .r4_3d_design import FAMILIES, EDITS, skeleton, scenarios, edit_scenario, registry
from .r4_3d_run import (
    REPORT,
    source,
    settings,
    sha,
    digest,
    dump,
    table,
    Domain,
    sample,
    specification,
    simulate,
    audit,
    load,
)
from .r4_3d_review import quarantined
from .plan_inbound_v2 import read

ROOT = Path("dataset/outputs/r4-phase3e")
PROTOCOL = REPORT / "r4_3e_protocol.md"


def recipe():
    return dict(
        previous=source(),
        code=sha(Path(__file__)),
        protocol=sha(PROTOCOL),
        review=sha(Path(__file__).with_name("r4_3d_review.py")),
    )


def slots():
    for i, (f, n, e) in enumerate(product(range(3), range(2), range(4))):
        for km, share in product((10.0, 20.0), (0.10, 0.30)):
            yield dict(
                base=i,
                family=FAMILIES[f],
                side=(26, 51)[n],
                edit=EDITS[e],
                split="validation" if e == (f + 2 * n) % 4 else "train",
                seed=920000 + i,
                km=km,
                share=share,
            )


def smooth(d, drawing):
    if d.family != "organic":
        return drawing
    rng = Random(f"curve-{d.seed}")
    a, b = rng.random() * tau, rng.random() * tau
    radius = 475 * d.km
    step = 2 * radius / (d.side - 1)

    def point(name):
        i, j = divmod(int(name), d.side)
        # Transverse displacement varies continuously along each corridor.
        x = i + 0.17 * sin(0.64 * j + 0.26 * i + a)
        y = j + 0.17 * sin(0.64 * i - 0.26 * j + b)
        return (
            (x + 0.17) * 2 * radius / (d.side - 1 + 0.34) - radius,
            (y + 0.17) * 2 * radius / (d.side - 1 + 0.34) - radius,
        )

    return replace(
        drawing, links=tuple(replace(l, points=(point(l.u), point(l.v))) for l in drawing.links)
    )


def compile_checked(d, drawing):
    g = compile_graph(drawing, Frame(half_m=d.km * 500))
    validate_geometry([r.points for r in g.roads])
    h = nx.DiGraph((a.u, a.v) for a in g.arcs)
    if len(h) != d.side**2 or not nx.is_strongly_connected(h):
        raise ValueError("Broken connectivity")
    return g


def pair(r):
    n, edit = r["side"], r["edit"]
    d = Design(r["family"], n, r["km"], r["seed"], 0.56, 2 if edit == "crossing" else n // 2)
    raw = smooth(d, generate(d))
    # generate() emits optional links first, then the n²-1 backbone links.
    roads = list(zip(raw.links[::2], raw.links[1::2], strict=True))
    optional = len(roads) - n * n + 1

    def cut(l):
        return (int(l.u) // n < n // 2) != (int(l.v) // n < n // 2)

    pool = [i for i in range(optional) if not cut(roads[i][0])]
    rng = Random(d.seed)
    rng.shuffle(pool)
    high = round(0.30 * len(roads))
    if high >= len(pool):
        raise ValueError("Insufficient optional roads")
    selected = (
        next(i for i in range(optional) if cut(roads[i][0]))
        if edit == "crossing"
        else (pool[0] if edit == "reversal" else pool[high])
    )
    one = set(pool[: round(r["share"] * len(roads))])
    eligible = set(pool[:high])
    before, after = [], []
    for i, (l, m) in enumerate(roads):
        # Consume identical draws across shares, including links still two-way.
        if i in eligible and rng.getrandbits(1) and i in one:
            l, m = m, l
        links = [l] if i in one else [l, m]
        before.extend(links)
        after.extend(links if i != selected else [m] if edit == "reversal" else [])
    if edit in ("addition", "crossing"):
        before, after = after, before
    a, b = (compile_checked(d, replace(raw, links=tuple(links))) for links in (before, after))
    return a, b, (roads[selected][0].u, roads[selected][0].v)


def location(r):
    return ROOT / digest(recipe())[:16] / digest(r)[:16]


def jobs(r):
    for j in range(4):
        seed = 960000 + 4 * r["base"] + j
        if not j:
            yield 125, seed
        yield 2000, seed


def complete(r):
    folder = location(r)
    marker = folder / "verified.json"
    if not marker.exists():
        return False
    meta = json.loads(marker.read_bytes())
    rows = read(folder / "cases.csv")
    required = {"graphs.json", "controls.json", "cases.csv"} | {x["key"] + ".zip" for x in rows}
    return (
        meta["row"] == r
        and meta["source"] == recipe()
        and len(rows) == 10
        and len(required) == 13
        and required == set(meta["files"])
        and all((folder / k).is_file() and sha(folder / k) == h for k, h in meta["files"].items())
    )


def run_case(folder, r, s, offers, n, seed):
    spec = specification(r, s, "inbound", n, seed)
    path = folder / (spec["key"] + ".zip")
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        previous = ROOT / "b4859695a6c4c66b" / digest(r)[:16] / path.name
        if path.exists():
            new = path
        elif previous.exists():
            # The key covers geometry, policy, load, seed, frame and simulator.
            # Replay the full audit before accepting this copy.
            new = Path(shutil.copyfile(previous, stage / path.name))
        else:
            new = simulate(spec, s, offers, stage)
        runtime = load(new, spec)["warnings"]
        if runtime:
            row, phases, _ = quarantined(new, spec, s, offers, stage)
        else:
            row, phases = audit(new, spec, s, offers, stage)
        if phases:
            raise ValueError("Unexpected signal")
        with zipfile.ZipFile(new) as z:
            records = csv.DictReader(io.StringIO(z.read("ledger.csv").decode()))
            ratios = [float(x["route_m"]) / float(x["distance"]) for x in records if x["route_m"]]
        if new != path:
            new.replace(path)
    return dict(runtime=runtime, median_route_ratio=median(ratios), **row)


def execute(r):
    folder = location(r)
    if complete(r):
        return "cached"
    folder.mkdir(parents=True, exist_ok=True)
    a, b, edge = pair(r)
    parent = next(scenarios(a))
    child = edit_scenario(parent, b)
    if parent.rule != "PFA" or a.digest == b.digest:
        raise ValueError("Incorrect treatment")
    dump(folder / "graphs.json", {g.digest: asdict(g) for g in (a, b)})
    dump(
        folder / "controls.json",
        {digest(settings(s.policy)): settings(s.policy) for s in (parent, child)},
    )
    rows = []
    for n, seed in jobs(r):
        offers = sample(Domain.square(r["km"]), "inbound", seed, n)
        for role, s in [("parent", parent), ("child", child)]:
            rows.append(dict(role=role, **run_case(folder, r, s, offers, n, seed)))
    table(folder / "cases.csv", rows)
    files = {x["key"] + ".zip": x["archive"] for x in rows}
    files.update({k: sha(folder / k) for k in ("graphs.json", "controls.json", "cases.csv")})
    dump(
        folder / "verified.json",
        dict(
            row=r, source=recipe(), files=files, edge=edge, signatures=[skeleton(g) for g in (a, b)]
        ),
    )
    return "review" if any(x["runtime"] or x["warnings"] for x in rows) else "verified"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rows = list(slots())
    registry()
    if args.check_only:
        print(sum(map(complete, rows)), len(rows))
        return
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(execute, r): r for r in rows}
        failed = []
        for i, f in enumerate(as_completed(futures), 1):
            try:
                state = f.result()
            except Exception as exc:
                failed.append((futures[f], repr(exc)))
                print(failed[-1], flush=True)
                continue
            print(i, state, flush=True)
    if failed:
        raise RuntimeError(len(failed))


if __name__ == "__main__":
    main()
