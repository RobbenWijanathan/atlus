"""Controlled orientation and reverse-edge placement on the frozen scale probes."""

from itertools import product
from random import Random
import networkx as nx
from .r4_3e import REPORT, FAMILIES, Design, read, table
from .r4_layouts import build
from .r4_3e_streets import detour, graph_stats


def variant(g, seed, method):
    roads = list(g.roads)
    edges = [(r.u, r.v) for r in roads]
    undirected = nx.Graph(edges)
    bridges = {frozenset(e) for e in nx.bridges(undirected)}
    two = {i for i, r in enumerate(roads) if len(r.arcs) == 2}
    fixed = {i for i, e in enumerate(edges) if frozenset(e) in bridges}
    if not fixed <= two:
        raise ValueError("Oriented bridge")
    rng = Random(seed)
    if method == "placement":
        two = fixed | set(rng.sample(sorted(set(range(len(edges))) - fixed), len(two) - len(fixed)))
    elif method == "traversal":
        rng.shuffle(edges)
        undirected = nx.Graph(edges)
    else:
        raise ValueError(method)
    # Each original two-way edge needs a direction when its exemption is moved.
    # Reproduce the generator traversal by inserting physical edges in generation order.
    return two, undirected


def oriented(g, d, seed, method):
    from .r4_layouts import generate
    from dataclasses import replace

    two, h = variant(g, seed, method)
    if method == "placement":
        links = generate(replace(d, one_way=0)).links[::2]
        lookup = {tuple(round(z, 3) for z in xy): i for i, xy in enumerate(g.nodes)}
        node = lambda xy: lookup[tuple(round(z, 3) for z in xy)]
        h = nx.Graph((node(l.points[0]), node(l.points[-1])) for l in links)
        root = node(
            next(l.points[0] if l.u == "0" else l.points[-1] for l in links if "0" in (l.u, l.v))
        )
    else:
        root = Random(seed).randrange(len(g.nodes))
    order = {v: i for i, v in enumerate(nx.dfs_preorder_nodes(h, source=root))}
    tree = set(nx.dfs_edges(h, source=root))
    edges = []
    for i, r in enumerate(g.roads):
        u, v = sorted((r.u, r.v), key=order.get)
        if (u, v) not in tree:
            u, v = v, u
        if method == "placement" and len(r.arcs) == 1 and g.arcs[r.arcs[0]].u != u:
            raise ValueError("Original orientation drift")
        edges.append((u, v, r.length))
        if i in two:
            edges.append((v, u, r.length))
    if len(edges) != len(g.arcs) or not nx.is_strongly_connected(
        nx.DiGraph((u, v) for u, v, _ in edges)
    ):
        raise ValueError("Direction count or reachability changed")
    return detour(g.nodes, edges, d.km)


def main():
    from dataclasses import replace

    original = {int(r["probe"]): r["graph"] for r in read(REPORT / "r4_3d_scale.csv")}
    out = []
    for i, (family, (side, km), _) in enumerate(
        product(FAMILIES, ((32, 10.0), (54, 20.0)), range(2))
    ):
        d = Design(family, side, km, seed=870000 + i, redundancy=0.54, one_way=0.85)
        g = build(d)
        if g.digest != original[i]:
            raise ValueError("Scale probe mismatch")
        attrs = dict(probe=i, km=km, family=family)
        for share in (0, 0.10, 0.30, 0.85):
            v = g if share == 0.85 else build(replace(d, one_way=share))
            if v.nodes != g.nodes or {frozenset((r.u, r.v)) for r in v.roads} != {
                frozenset((r.u, r.v)) for r in g.roads
            }:
                raise ValueError("Physical geometry changed")
            out.append(
                dict(**attrs, share=share, method="original", seed=d.seed, **graph_stats(v, km))
            )
        for method, seed in product(("placement", "traversal"), range(981000, 981005)):
            out.append(
                dict(**attrs, share=0.85, method=method, seed=seed, **oriented(g, d, seed, method))
            )
        print(i, flush=True)
    table(REPORT / "r4_3e_direction.csv", out)


if __name__ == "__main__":
    main()
