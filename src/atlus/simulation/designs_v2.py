"""Versioned synthetic drawings. Generate geometry only, never simulation labels."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.spatial import Delaunay

from .graph_v2 import Drawing, Frame, Link, compile_graph

VERSION = "synthetic-layout-1"
DEV = ("grid", "ring", "branch", "mesh")
RESERVED = ("barrier", "mixed")
SIZES = {"sparse": 13, "medium": 23, "dense": 33}


def schedule():
    for family, size, level, rep in product(DEV + RESERVED, SIZES, ("low", "high"), (1, 2)):
        parent = f"{family}-{size}-{level}-{rep}"
        seed = int(sha256(f"{VERSION}/{parent}".encode()).hexdigest()[:8], 16)
        yield dict(
            parent=parent,
            seed=seed,
            family=family,
            size=size,
            redundancy=level,
            role="development" if family in DEV else "reserved",
        )


def lattice(spec, rng):
    """Candidate undirected edges. Each ring joins its next outer ring radially."""
    n = SIZES[spec["size"]]
    m = n // 2
    family = spec["family"]
    points = np.array(list(product(range(-m, m + 1), repeat=2)), float)
    radius = np.max(abs(points), axis=1)

    def node(i, j):
        return (i + m) * n + j + m

    edges = set()
    if family in ("mixed", "ring"):
        # Grid outside the inner rings for mixed. Round only the ring part.
        limit = m if family == "ring" else (m + 1) // 2
        for r in range(1, limit + 1):
            # Project each square perimeter onto a rounded ring. The final
            # shell stays square so the fixed service frame keeps its corners.
            ids = np.flatnonzero(radius == r)
            t = 0.8 * min(1.0, (limit - r) / max(1, limit * 0.4))
            points[ids] *= (1 - t + t * r / np.linalg.norm(points[ids], axis=1))[:, None]
            for k in ids:
                i, j = divmod(int(k), n)
                i, j = i - m, j - m
                for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if max(abs(a), abs(b)) == r:
                        edges.add(tuple(sorted((int(k), node(a, b)))))
                # Connect existing inner vertices out along approximately
                # fixed bearings. Do not fan every outer vertex into the hub.
                a, b = round(i * (r - 1) / r), round(j * (r - 1) / r)
                if r == 1 or (round(a * r / (r - 1)), round(b * r / (r - 1))) == (i, j):
                    edges.add(tuple(sorted((int(k), node(a, b)))))
    else:
        limit = 0
    jitter = {"mesh": 0.27, "branch": 0.18, "grid": 0.08}.get(family, 0.045)
    points += rng.uniform(-jitter, jitter, points.shape)
    points = np.round(points * (5400 / m), 3)
    if family == "mesh":
        for a, b, c in Delaunay(points).simplices.tolist():
            for u, v in ((a, b), (b, c), (c, a)):
                if np.linalg.norm(points[u] - points[v]) < 1.9 * 5400 / m:
                    edges.add(tuple(sorted((u, v))))
    else:
        crossings = set(rng.choice(n, 2 if spec["redundancy"] == "low" else 5, replace=False))
        for u in range(n * n):
            for v in (u + 1, u + n):
                if v >= n * n or (v == u + 1 and v % n == 0):
                    continue
                if limit and max(radius[u], radius[v]) <= limit:
                    continue
                if family == "barrier" and v == u + n and u // n == m and u % n not in crossings:
                    continue
                edges.add((u, v))
    rejected = []
    if family == "mesh":
        # Delaunay hull edges can be nearly collinear with shorter roads.
        # Retain the shortest arms first, recording every excluded candidate.
        arms = [[] for _ in points]

        def length(edge):
            a, b = points[list(edge)]
            return float(np.sum((a - b) ** 2)), edge

        chosen = []
        for u, v in sorted(edges, key=length):
            delta = points[u] - points[v]
            d = delta / np.linalg.norm(delta)
            if any(d @ prior > 0.9659 for prior in arms[v]) or any(
                -d @ prior > 0.9659 for prior in arms[u]
            ):
                rejected.append([(u, v), "mesh arm below 15 degrees"])
                continue
            arms[v].append(d)
            arms[u].append(-d)
            chosen.append((u, v))
        edges = chosen
    return points, sorted(edges), rejected


def connect(points, edges, spec, rng):
    """Random spanning tree plus cycles. Reserve chords for paired edits."""
    parent = list(range(len(points)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    weights = rng.random(len(edges))
    if spec["family"] == "mesh":
        weights += (
            np.linalg.norm(points[[i for i, j in edges]] - points[[j for i, j in edges]], axis=1)
            / 900
        )
    tree, extra = [], []
    for k in np.argsort(weights):
        u, v = edges[k]
        a, b = root(u), root(v)
        if a != b:
            parent[a] = b
            tree.append((u, v))
        else:
            extra.append((u, v))
    if len(tree) != len(points) - 1 or len(extra) < 3:
        raise ValueError("insufficient connected candidates")
    rng.shuffle(extra)
    low, high = (0.02, 0.12) if spec["family"] == "branch" else (0.35, 0.80)
    count = max(2, int(len(extra) * (low if spec["redundancy"] == "low" else high)))
    return tree, extra[:count], extra[count:]


def validate_geometry(lines):
    """At grade, every intersection must be one shared endpoint."""
    geoms = np.array([sh.LineString(line) for line in lines])
    if np.min(sh.length(geoms)) < 30 or not sh.is_simple(geoms).all():
        raise ValueError("short or self-crossing road")
    i, j = sh.STRtree(geoms).query(geoms, predicate="intersects")
    i, j = i[i < j], j[i < j]
    ends = np.array([[line[0], line[-1]] for line in lines])
    shared = (ends[i, :, None, :] == ends[j, None, :, :]).all(-1).any((1, 2))
    if not shared.all() or not sh.touches(geoms[i], geoms[j]).all():
        raise ValueError("unmarked crossing")
    # Detect near-coincident arms at common endpoints.
    arms = {}
    for line in lines:
        for p, q in ((line[0], line[1]), (line[-1], line[-2])):
            arms.setdefault(p, []).append(np.arctan2(q[1] - p[1], q[0] - p[0]))
    angles = [
        min(b - a for a, b in zip(s, s[1:] + [s[0] + 2 * np.pi]))
        for s in map(sorted, arms.values())
        if len(s) > 1
    ]
    if angles and np.degrees(min(angles)) < 12:
        raise ValueError("acute junction")


def drawing(points, edges, one_way, bend=None):
    lines, links = [], []
    for u, v in edges:
        a, b = points[u], points[v]
        line = (tuple(a), tuple(b))
        if bend == (u, v):
            dx, dy = b - a
            mid = (a + b) / 2 + 0.12 * np.array([-dy, dx])
            line = (tuple(a), tuple(mid.round(3)), tuple(b))
        lines.append(line)
        links.append(Link(str(u), str(v), line))
        if (u, v) != one_way:
            links.append(Link(str(v), str(u), line[::-1]))
    validate_geometry(lines)
    return Drawing(tuple(links), protected=tuple(map(str, range(len(points)))))


def generate(spec):
    """Keep one bidirectional spanning tree in every sibling to protect reachability."""
    rng = np.random.default_rng(spec["seed"])
    points, edges, rejected = lattice(spec, rng)
    tree, chords, reserve = connect(points, edges, spec, rng)
    directed = chords[0]
    base = tree + chords
    # All edits relative to the same parent, never chained.
    variants = ["parent", "shortcut", "removal", "reversal"]
    bend = None
    for idx in rng.permutation(len(tree))[:12]:
        candidate = tree[idx]
        try:
            drawing(points, base, directed, candidate)
        except ValueError as e:
            rejected.append([candidate, str(e)])
            continue
        variants.append("length")
        bend = candidate
        break
    return dict(
        spec,
        version=VERSION,
        points=points.tolist(),
        edges=base,
        one_way=directed,
        added=reserve[0],
        removed=chords[-1],
        bent=bend,
        rejected=rejected,
        half_m=5000,
    ), variants


def materialize(record, edit):
    """Reconstruct a drawing from the stored geometry, including after JSON reload."""
    edges = list(map(tuple, record["edges"]))
    one = tuple(record["one_way"])
    bend = None
    if edit == "shortcut":
        edges.append(tuple(record["added"]))
    elif edit == "removal":
        edges.remove(tuple(record["removed"]))
    elif edit == "reversal":
        edges[edges.index(one)] = one[::-1]
        one = one[::-1]
    elif edit == "length" and record["bent"] is not None:
        bend = tuple(record["bent"])
    elif edit != "parent":
        raise ValueError("Unknown or infeasible edit")
    return drawing(np.asarray(record["points"]), edges, one, bend)


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    index = []
    seen = set()
    for spec in schedule():
        record, variants = generate(spec)
        record["graphs"] = {}
        for edit in variants:
            g = compile_graph(materialize(record, edit), Frame(half_m=record["half_m"]))
            if g.digest in seen:
                raise ValueError("Duplicate drawing")
            seen.add(g.digest)
            record["graphs"][edit] = g.digest
            index.append(
                dict(
                    **spec,
                    edit=edit,
                    graph=g.digest,
                    nodes=len(g.nodes),
                    roads=len(g.roads),
                    arcs=len(g.arcs),
                    metres=sum(r.length for r in g.roads),
                )
            )
        (dest / (spec["parent"] + ".json")).write_text(
            json.dumps(record, separators=(",", ":")), encoding="utf8"
        )
        if spec["parent"].endswith("dense-high-2"):
            print(len(index), spec["parent"], flush=True)
    (dest / "manifest.json").write_text(json.dumps(index, indent=1), encoding="utf8")
    print(Counter((r["role"], r["edit"]) for r in index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    build(parser.parse_args().dest)
