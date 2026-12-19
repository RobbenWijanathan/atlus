"""CPU compilation of train inputs. No outcomes in this module."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import zipfile

import networkx as nx
import numpy as np

from .r4_phase4 import BUNDLE, LOCK, REPORT, sha
from .r4_phase4_probe import SEEDS, N, Domain, sample, snap, assign, Trip, Position, Bank
from .graph_v2 import Graph, Frame, Road, Arc

ROOT = Path("dataset/outputs/r4b")
PATTERNS = ("inbound", "distributed", "local", "cross")


def verify(bundle=BUNDLE):
    lock = json.loads((REPORT / "r4_phase4_lock.json").read_bytes())
    if sha(bundle) != LOCK or lock["bundle"] != LOCK:
        raise ValueError("Release mismatch")
    for name, digest in lock["files"].items():
        if sha(Path(name)) != digest:
            raise ValueError("Registration mismatch " + name)


def rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read("train/" + name + ".csv").decode())))


def grid(xy, n):
    if np.any(np.abs(xy) > 0.500001):
        raise ValueError("Outside frame")
    x, y = np.clip(((xy + 0.5) * n).astype(int), 0, n - 1).T
    return x + n * y


@lru_cache(None)
def banks(km, pattern):
    domain = Domain.square(km)
    reference = sample(domain, pattern, 4100003, 65536)
    pi = np.bincount(grid(reference.xy[:, 0] / (1000 * km), 4), minlength=16) / 65536
    return [sample(domain, pattern, seed, N) for seed in SEEDS], pi


def probes(g, c, offers, radius):
    ids, pos, walk = snap(g, offers.xy, radius)
    keep = np.flatnonzero(ids.min(1) >= 0)
    direct = offers.metres
    trips = tuple(
        Trip(
            Position(int(ids[i, 0]), pos[i, 0]),
            Position(int(ids[i, 1]), pos[i, 1]),
            direct[i],
            int(offers.scheduled[i]),
        )
        for i in keep
    )
    routes = assign(g, c["mask"], Bank(g.digest, trips)).routes
    visits, dist, sizes = [], [], np.zeros(N, int)
    data = np.zeros((N, 8))
    data[keep, 3] = 1
    data[keep, 4] = walk[keep].sum(1)
    for i, route in zip(keep, routes, strict=True):
        if route is None:
            raise ValueError("Unsupported unreachable request")
        if route.metres <= 1e-5:
            continue
        path = route.arcs
        lengths = [g.arcs[a].length for a in path]
        lengths[-1] = route.arrival_m
        lengths[0] -= route.depart_m
        if abs(sum(lengths) - route.metres) > 1e-5 or min(lengths) < -1e-6:
            raise ValueError("Invalid partial route")
        t = sum(d * 3.6 / c["speeds"][a] for a, d in zip(path, lengths))
        data[i, :3] = (
            np.clip((4 - (t + 0.72 * data[i, 4]) / (0.09 * direct[i])) / 3, 0, 1),
            np.clip((4 - t / (0.09 * direct[i])) / 3, 0, 1),
            1,
        )
        data[i, 5:] = route.metres, route.metres / direct[i], len(path)
        visits.extend(path)
        dist.extend(lengths)
        sizes[i] = len(path)
    return data, visits, dist, sizes


def summary(x):
    if not len(x):
        return np.r_[np.zeros(7 * x.shape[1]), 1.0]
    return np.r_[
        x.sum(0), x.mean(0), x.std(0), np.percentile(x, [50, 90, 99], axis=0).ravel(), x.max(0), 0.0
    ]


def concentration(load):
    p = load / max(load.sum(), 1e-12)
    return [p @ p, np.sort(p)[-max(1, int(np.ceil(len(p) * 0.01))) :].sum()]


def render(lines, arc, node, xy, od, width):
    # Split every segment at pixel boundaries. Each interval belongs to exactly one pixel.
    seg = np.concatenate([np.stack((p[:-1], p[1:]), 1) for p in lines])
    owner = np.repeat(np.arange(len(lines)), [len(p) - 1 for p in lines])
    start = seg[:, 0]
    delta = seg[:, 1] - start
    lengths = np.linalg.norm(delta, axis=1)
    theta = np.arctan2(delta[:, 1], delta[:, 0])
    bins = np.floor((theta * 4 / np.pi + 0.5) % 8).astype(int)
    uv = (seg / width + 0.5) * 256
    parts = [np.arange(len(seg), dtype=float)]
    for a, b in uv.transpose(2, 1, 0):
        lo = np.floor(np.minimum(a, b)) + 1
        counts = np.maximum(0, np.ceil(np.maximum(a, b)) - lo).astype(int)
        k = np.repeat(np.arange(len(seg)), counts)
        boundary = lo[k] + np.arange(len(k)) - np.repeat(counts.cumsum() - counts, counts)
        parts.append(k + (boundary - a[k]) / (b[k] - a[k]))
    cut = np.sort(np.concatenate(parts))
    dt = np.diff(cut, append=len(seg))
    k = cut[dt > 0].astype(int)
    span = dt[dt > 0]
    mid = start[k] + delta[k] * (cut[dt > 0] - k + span / 2)[:, None]
    pixel = grid(mid / width, 256)
    idx = owner[k]
    metres = lengths[k] * span
    image = np.zeros((65536, 32))
    np.add.at(image, (pixel, bins[k]), metres)
    np.add.at(image, (pixel, bins[k] + 8), metres * arc[idx, -1])
    np.add.at(image[:, 16:21], pixel, metres[:, None] * np.c_[np.ones(len(arc)), arc[:, 1:5]][idx])
    image[:, 18:21] /= np.maximum(image[:, 16:17], 1e-12)
    np.add.at(image[:, 21:28], grid(xy, 256), node[:, :7])
    for i in range(2):
        np.add.at(image[:, 28 + i], grid(od[:, i], 256), 1)
    np.add.at(image[:, 30:], grid(xy, 256), node[:, 7:9])
    image[:, 30:] /= np.maximum(image[:, 21:22], 1)
    if not np.isclose(image[:, 16].sum(), arc[:, 0].sum()):
        raise ValueError("Lost length")
    used = np.flatnonzero(image.any(1))
    link = idx * 64 + grid(mid / width, 8)
    keys, inv = np.unique(link, return_inverse=True)
    overlap = np.unique(np.stack([pixel, idx], 1), axis=0)
    return dict(
        pixel=used,
        image=image[used],
        region=keys % 64,
        road=keys // 64,
        length=np.bincount(inv, weights=metres),
        overlaps=(np.bincount(overlap[:, 0]) > 1).sum(),
    )


def compile_inputs(g, c, km, pattern, radius, loads):
    width = km * 1000
    xy = np.asarray(g.nodes) / width
    u, v = np.array([(a.u, a.v) for a in g.arcs]).T
    moves = np.array(g.movements)
    mask = np.asarray(c["mask"])
    if (
        mask.dtype != bool
        or mask.shape != (len(moves),)
        or len(c["junctions"]) != len(xy)
        or len(u) != len(c["speeds"])
        or len(u) != len(c["priorities"])
        or np.any(v[moves[:, 0]] != u[moves[:, 1]])
        or g.frame.half_m != width / 2
    ):
        raise ValueError("Invalid controls or frame")
    lines = [np.asarray(g.roads[a.road].points)[:: -1 if a.reverse else 1] for a in g.arcs]
    first = np.array([p[1] - p[0] for p in lines])
    last = np.array([p[-1] - p[-2] for p in lines])
    src, dst = moves[mask].T
    angle = np.arctan2(*first[dst].T[::-1]) - np.arctan2(*last[src].T[::-1])
    angle = np.arctan2(np.sin(angle), np.cos(angle))
    samples, pi = banks(km, pattern)
    od = np.concatenate([b.xy for b in samples]) / width
    obs, path, dist, size = [
        np.concatenate(a) for a in zip(*(probes(g, c, b, radius) for b in samples))
    ]
    if not len(path):
        raise ValueError("No routed support")
    offsets = np.r_[0, size.cumsum()]
    owner = np.repeat(np.arange(len(size)), size)
    transitions = owner[:-1] == owner[1:]
    key = src * len(u) + dst
    travel = (path[:-1] * len(u) + path[1:])[transitions]
    order = key.argsort()
    pick = order[np.searchsorted(key[order], travel)]
    if not np.array_equal(key[pick], travel):
        raise ValueError("Illegal movement")
    cells = grid(od[:, 0], 4)
    regions = np.stack([grid(od[:, j], 8) for j in range(2)])
    counts = np.bincount(regions[0] * 64 + regions[1], minlength=4096).reshape(64, 64)
    priority = np.array(c["priorities"])
    junction = np.array(c["junctions"])
    rad = c.get("node_radius_m") or 0

    def nodes(index, weights=None):
        return np.bincount(index, weights=weights, minlength=len(xy))

    dg = nx.DiGraph(zip(u, v))
    dg.add_nodes_from(range(len(xy)))
    bridges = set(map(frozenset, nx.bridges(dg.to_undirected())))
    bridge = [
        frozenset((i, j)) in bridges and len(g.roads[a.road].arcs) > 0
        for i, j, a in zip(u, v, g.arcs)
    ]
    components = []
    for fn in (nx.weakly_connected_components, nx.strongly_connected_components):
        share = np.zeros(len(xy))
        for group in fn(dg):
            share[list(group)] = len(group) / len(xy)
        components.append(share)
    identities = [
        hashlib.sha256(json.dumps([p.tolist(), g.roads[a.road].level]).encode()).digest()
        for a, p in zip(g.arcs, lines)
    ]
    controls = [[] for _ in u]
    for (i, j), ok in zip(moves, mask):
        controls[i].append((identities[j], bool(ok)))
    codes = np.array(
        [
            hashlib.sha256(
                name
                + repr(
                    (
                        sorted(turns),
                        c["speeds"][i],
                        c["priorities"][i],
                        g.roads[g.arcs[i].road].access,
                        c["junctions"][v[i]],
                        rad,
                        c["cycle"] if junction[v[i]] == "traffic_light" else None,
                    )
                ).encode()
            ).hexdigest()
            for i, (name, turns) in enumerate(zip(identities, controls))
        ]
    )
    bearing = np.arctan2(*first.T[::-1])
    for f in loads:
        rate = int(f["offered"])
        flow = np.bincount(path, minlength=len(u)) * rate / len(obs)
        turn = np.bincount(pick, minlength=len(src)) * rate / len(obs)
        node = np.column_stack(
            [
                np.ones(len(xy)),
                junction == "traffic_light",
                junction == "priority_stop",
                nodes(v[src]),
                nodes(v[moves[~mask, 0]]),
                nodes(v[src], turn),
                nodes(v[src], turn * abs(angle)),
                np.full(len(xy), rad),
                np.full(len(xy), "node_radius_m" in c),
                nodes(v),
                nodes(u),
                *components,
            ]
        )
        arc = np.column_stack(
            [
                [a.length for a in g.arcs],
                [len(g.roads[a.road].arcs) == 1 for a in g.arcs],
                c["speeds"],
                priority,
                [g.roads[a.road].access for a in g.arcs],
                bridge,
                np.cos(bearing),
                np.sin(bearing),
                xy[u],
                xy[v],
                node[u, 9:11],
                node[v, 9:11],
                node[v, 1:5],
                node[v, 7:9],
                [g.roads[a.road].level for a in g.arcs],
                flow / 1800,
                flow,
            ]
        )
        edge = np.column_stack(
            [
                np.sin(angle),
                np.cos(angle),
                u[src] == v[dst],
                priority[dst] - priority[src],
                node[v[src], 1:3],
                turn,
            ]
        )
        context = np.r_[
            km, radius, np.log1p(rate), rate / km**2, c["cycle"] or 0, np.array(PATTERNS) == pattern
        ]

        def aggregate(j):
            def part(a, loc):
                return a if j is None else a[loc == j]

            a, n, t, r = (
                part(arc, grid(xy[u], 4)),
                part(node, grid(xy, 4)),
                part(edge, grid(xy[v[src]], 4)),
                part(obs, cells),
            )
            area = km**2 / (1 if j is None else 16)
            return np.r_[
                r[:, :4].sum(0) / max(len(r), 1),
                r[:, 2].sum() == 0,
                len(n) / area,
                a[:, 0].sum() / area,
                concentration(a[:, -1]),
                concentration(t[:, -1]),
                a[:, -1] @ a[:, 3],
                a[:, -1] @ a[:, 16],
                t[:, -1] @ abs(t[:, 0]),
                summary(a[:, [0, 1, 2, 3, 4, 5, -2, -1]]),
                summary(n[:, 1:]),
                summary(t),
                summary(r),
                context,
            ]

        yield (
            f["key"],
            dict(
                common=aggregate(None),
                local=np.stack([aggregate(i) for i in range(16)]),
                arc=arc,
                edge=edge,
                src=src,
                dst=dst,
                flow=flow,
                od=counts,
                pi=pi,
                origin=cells,
                path=path,
                offsets=offsets,
                dist=dist,
                utility=obs[:, 0],
                codes=codes,
                nodes=len(xy),
                **render(lines, arc, node, xy, od, width),
            ),
        )


def worker(group):
    todo = [f for f in group if not (ROOT / "features" / (f["key"] + ".npz")).exists()]
    if not todo:
        return
    f = todo[0]
    with zipfile.ZipFile(BUNDLE) as z:
        raw = json.loads(z.read("train/graphs/" + f["graph"] + ".json"))
        c = json.loads(z.read("train/controls/" + f["controls"] + ".json"))
    if raw["digest"] != f["graph"]:
        raise ValueError("Identity")
    raw.update(
        frame=Frame(**raw["frame"]),
        roads=tuple(Road(**x) for x in raw["roads"]),
        arcs=tuple(Arc(**x) for x in raw["arcs"]),
    )
    for key, data in compile_inputs(
        Graph(**raw), c, float(f["km"]), f["workload"], int(f["radius"]), todo
    ):
        file = ROOT / "features" / (key + ".npz")
        tmp = file.with_suffix(".partial.npz")
        np.savez_compressed(
            tmp,
            **{
                k: np.asarray(x, dtype=np.float32)
                if np.asarray(x).dtype.kind == "f" and k not in ("common", "utility", "pi", "local")
                else x
                for k, x in data.items()
            },
        )
        tmp.replace(file)


def validate_input(f):
    if set(f) != {"key", "graph", "controls", "km", "workload", "offered", "radius"}:
        raise ValueError("Unexpected input column")


def main():
    verify()
    groups = defaultdict(list)
    with zipfile.ZipFile(BUNDLE) as z:
        for f in rows(z, "inputs"):
            validate_input(f)
            groups[tuple(f[k] for k in ("graph", "controls", "km", "workload", "radius"))].append(f)
    (ROOT / "features").mkdir(parents=True, exist_ok=True)
    marker = ROOT / "compiler.json"
    version = dict(bundle=LOCK, source=sha(Path(__file__)))
    if marker.exists() and json.loads(marker.read_text()) != version:
        raise ValueError("Compiler changed. Build in a fresh cache.")
    if not marker.exists() and any((ROOT / "features").glob("*.npz")):
        raise ValueError("Unversioned feature cache")
    marker.write_text(json.dumps(version))
    with ProcessPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(worker, groups.values()), 1):
            if i % 50 == 0:
                print(i, len(groups), flush=True)


if __name__ == "__main__":
    main()
