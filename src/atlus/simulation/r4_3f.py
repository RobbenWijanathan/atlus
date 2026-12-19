"""Frozen capacity and intervention panel for R4."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
from pathlib import Path
from random import Random
import json
import networkx as nx
from .r4_3e import (
    Domain,
    sample,
    run_case,
    REPORT,
    recipe,
    digest,
    sha,
    read,
    table,
    dump,
    settings,
    skeleton,
    scenarios,
    edit_scenario,
    Design,
    generate,
    validate_geometry,
)
from .graph_v2 import Drawing, Frame, Link, compile_graph
from .r4_3b_calibration import calibration

ROOT = Path("dataset/outputs/r4-phase3f")
FAMILIES = ("triangular", "hexagonal", "radial")
EDITS = ("median_link", "high_link", "crossings")


def version():
    return dict(
        code=sha(Path(__file__)),
        protocol=sha(REPORT / "r4_3f_protocol.md"),
        previous=recipe(),
        networkx=nx.__version__,
    )


def slots():
    for i, (block, f, e) in enumerate(product(range(4), range(3), range(3))):
        yield dict(
            group=i,
            family=FAMILIES[f],
            edit=EDITS[e],
            seed=1100000 + i,
            side=(8, 10, 12, 14)[(block + f + e) % 4],
            km=(2.5, 5.0)[(block + f + e // 2) % 2],
            split="validation" if block == 3 else "train",
        )


def layout(r):
    n = r["side"]
    if r["family"] == "radial":
        links = generate(Design("radial", n, r["km"], r["seed"])).links[::2]
        return [(int(l.u), int(l.v), l.points) for l in links]
    h = (
        nx.triangular_lattice_graph(n, 2 * n)
        if r["family"] == "triangular"
        else nx.hexagonal_lattice_graph(n // 2, n // 2 + 1)
    )
    h = nx.convert_node_labels_to_integers(h, ordering="sorted")
    pts = nx.get_node_attributes(h, "pos")
    x, y = zip(*pts.values())
    scale = 950 * r["km"] / max(max(x) - min(x), max(y) - min(y))

    def point(u):
        return (
            (pts[u][0] - (min(x) + max(x)) / 2) * scale,
            (pts[u][1] - (min(y) + max(y)) / 2) * scale,
        )

    return [(u, v, (point(u), point(v))) for u, v in sorted(h.edges)]


def pair(r):
    rng = Random(r["seed"])
    roads = layout(r)
    vertices = {u: p for a, b, line in roads for u, p in ((a, line[0]), (b, line[-1]))}
    n = r["side"]

    def left(u):
        if r["family"] == "radial":
            return u // n < n // 2
        return vertices[u][0] < 0

    def boundary(i):
        a, b, _ = roads[i]
        return left(a) != left(b)

    ids = list(range(len(roads)))
    rng.shuffle(ids)
    multi = r["edit"] == "crossings"
    if multi:
        ids.sort(key=boundary)
    h = nx.Graph()
    h.add_nodes_from(vertices)
    tree = nx.utils.UnionFind(vertices)
    optional = []
    for i in ids:
        u, v, line = roads[i]
        if tree[u] != tree[v]:
            tree.union(u, v)
        elif not (multi and boundary(i)) and rng.random() > 0.58:
            continue
        else:
            optional.append(i)
        h.add_edge(u, v, index=i)
    full = {attrs["index"] for _, _, attrs in h.edges(data=True)}
    if multi:
        cuts = [i for i in optional if boundary(i)]
        if sum(map(boundary, full)) - len(cuts) != 1 or len(cuts) < 2:
            raise ValueError("Partition must retain one crossing")
        change = set(cuts)
    else:
        centrality = nx.edge_betweenness_centrality(h)
        values = {h[a][b]["index"]: value for (a, b), value in centrality.items()}
        eligible = sorted(
            full - {h[a][b]["index"] for a, b in nx.bridges(h)}, key=lambda i: (values[i], i)
        )
        change = {eligible[-1 if r["edit"] == "high_link" else len(eligible) // 2]}

    def build(indices):
        links = []
        for i in sorted(indices):
            u, v, line = roads[i]
            links.extend([Link(str(u), str(v), line), Link(str(v), str(u), line[::-1])])
        g = compile_graph(
            Drawing(tuple(links), protected=tuple(map(str, vertices))), Frame(half_m=r["km"] * 500)
        )
        validate_geometry([x.points for x in g.roads])
        if (
            len(g.nodes) != len(vertices)
            or len(g.roads) != len(indices)
            or not nx.is_strongly_connected(nx.DiGraph((a.u, a.v) for a in g.arcs))
        ):
            raise ValueError("Graph integrity")
        return g

    a, b = build(full - change), build(full)
    if a.nodes != b.nodes:
        raise ValueError("Moved vertices")
    return a, b


def registry():
    prior = {
        x[k]
        for file in ("r4_3d_parents", "r4_3e_index")
        for x in read(REPORT / (file + ".csv"))
        for k in ("parent_topology", "child_topology")
    }
    prior.update(x["topology"] for x in read(REPORT / "r4_3d_scale.csv"))
    rows = []
    for r in slots():
        a, b = pair(r)
        keys = [skeleton(a), skeleton(b)]
        if prior.intersection(keys) or keys[0] == keys[1]:
            raise ValueError(("Skeleton overlap", r))
        prior.update(keys)
        rows.append(
            dict(
                **r,
                parent=a.digest,
                child=b.digest,
                parent_topology=keys[0],
                child_topology=keys[1],
                added=len(b.roads) - len(a.roads),
            )
        )
    return rows


def folder(r):
    return ROOT / digest(version())[:16] / str(r["group"])


def jobs(r):
    for seed in range(1200000 + 2 * r["group"], 1200002 + 2 * r["group"]):
        for n in (125, 2000, 4000):
            yield n, seed


def verify(r):
    f = folder(r)
    meta = json.loads((f / "verified.json").read_bytes())
    rows = read(f / "cases.csv")
    expected = {(n, seed, role) for n, seed in jobs(r) for role in ("parent", "child")}
    paths = {"cases.csv", "graphs.json", "controls.json"}
    for x in rows:
        identity = int(x["offered"]), int(x["seed"]), x["role"]
        name = x["key"] + ".zip"
        if (
            identity not in expected
            or r[x["role"]] != x["graph"]
            or name in paths
            or meta["files"][name] != x["archive"]
        ):
            raise ValueError("Case mismatch")
        expected.remove(identity)
        paths.add(name)
    if (
        expected
        or meta["row"] != r
        or meta["version"] != version()
        or set(meta["files"]) != paths
        or any(sha(f / k) != v for k, v in meta["files"].items())
    ):
        raise ValueError("Incomplete or stale group")
    return rows


def execute(r):
    f = folder(r)
    f.mkdir(parents=True, exist_ok=True)
    if not (f / "verified.json").exists():
        a, b = pair(r)
        if (a.digest, b.digest) != (r["parent"], r["child"]):
            raise ValueError("Drawing drift")
        p = next(scenarios(a))
        q = edit_scenario(p, b)
        if p.rule != "PFA" or q.rule != "PFA":
            raise ValueError("Unexpected control")
        dump(f / "graphs.json", {g.digest: asdict(g) for g in (a, b)})
        dump(f / "controls.json", {digest(settings(s.policy)): settings(s.policy) for s in (p, q)})
        rows = []
        domain = Domain.square(r["km"])
        loads = calibration(domain, "inbound", priority_extension=True).loads
        for n, seed in jobs(r):
            if n not in loads:
                raise ValueError("Unexpected load")
            bank = sample(domain, "inbound", seed, n)
            for role, s in [("parent", p), ("child", q)]:
                rows.append(dict(role=role, **run_case(f, r, s, bank, n, seed)))
        table(f / "cases.csv", rows)
        files = {x["key"] + ".zip": x["archive"] for x in rows}
        files.update({k: sha(f / k) for k in ("graphs.json", "controls.json", "cases.csv")})
        dump(f / "verified.json", dict(version=version(), row=r, files=files))
    return (
        "review" if any(int(x["warnings"]) + int(x["runtime"]) for x in verify(r)) else "verified"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--design-only", action="store_true")
    args = parser.parse_args()
    rows = registry()
    table(REPORT / "r4_3f_design.csv", rows)
    print("registered", len(rows), flush=True)
    if args.design_only:
        return
    failed = []
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(execute, r): r["group"] for r in rows}
        for i, t in enumerate(as_completed(tasks), 1):
            try:
                print(i, tasks[t], t.result(), flush=True)
            except Exception as exc:
                print(i, tasks[t], repr(exc), flush=True)
                failed.append(tasks[t])
    if failed:
        raise RuntimeError(failed)


if __name__ == "__main__":
    main()
