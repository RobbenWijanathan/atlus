"""Generate policy-independent endpoint banks and independent static probes."""

import numpy as np
import shapely as sh
from scipy.stats import qmc

from .geometry import BANDS, propose
from .routing_v2 import Bank, Position, Trip


class Snapper:
    def __init__(self, graph):
        self.ids = np.array([i for i, r in enumerate(graph.roads) if r.access], int)
        if not len(self.ids):
            raise ValueError("No accessible roads")
        self.lines = np.array([sh.LineString(graph.roads[i].points) for i in self.ids])
        self.tree = sh.STRtree(self.lines)

    def snap(self, xy):
        points = sh.points(xy.reshape(-1, 2))
        (rows, links) = self.tree.query_nearest(points, max_distance=500)
        order = np.lexsort((links, rows))
        first = order[np.flatnonzero(np.diff(rows[order], prepend=-1))]
        rows, links = rows[first], links[first]
        lines = self.lines[links]
        offsets = sh.line_locate_point(lines, points[rows])
        coords = sh.get_coordinates(sh.line_interpolate_point(lines, offsets))
        snapped = np.full((len(points), 2), np.nan)
        ids = np.full(len(points), -1, int)
        pos = np.zeros(len(points))
        ids[rows], pos[rows], snapped[rows] = self.ids[links], offsets, coords
        return ids.reshape(-1, 2), pos.reshape(-1, 2), snapped.reshape(-1, 2, 2)


def _bank(graph, workload, seed, count, probe):
    if workload not in BANDS or count <= 0:
        raise ValueError("Invalid workload or size")
    lo, hi = BANDS[workload]
    half = graph.frame.half_m
    bins = (hi - lo) // 500
    pools = [[] for _ in range(bins)]
    snapper = Snapper(graph)
    seq = [seed, list(BANDS).index(workload)]
    sequence = qmc.Sobol(4, scramble=True, seed=seed) if probe else None
    order = np.random.default_rng(seq + [1]).permutation(bins)
    quota = np.bincount(np.resize(order, count), minlength=bins)
    limit = 2**20 if probe else 200000
    chunk = 8192 if probe else 10000
    for start in range(0, limit, chunk):
        if probe:
            xy = (2 * sequence.random(chunk).reshape(-1, 2, 2) - 1) * half
            if workload == "inbound":
                xy[:, 1] *= min(1.0, 1000 / half)
                xy = xy[np.linalg.norm(xy[:, 1], axis=1) <= 1000]
            dist = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1)
            xy = xy[(dist >= lo) & (dist < hi)]
        else:
            # Count proposals after the original distance and frame constraints,
            # as in v1. The post-snap eligibility check still applies.
            block_seed = np.random.SeedSequence([seed, start]).generate_state(1)[0]
            xy = propose(workload, chunk, int(block_seed), half=half)
        if not len(xy):
            continue
        ids, pos, points = snapper.snap(xy)
        d = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
        valid = (d >= lo) & (d < hi)
        if workload == "inbound":
            valid &= np.linalg.norm(points[:, 1], axis=1) <= 1000 + 1e-7
        for k in np.flatnonzero(valid):
            b = int((d[k] - lo) // 500)
            if len(pools[b]) < quota[b]:
                pools[b].append(
                    (
                        Position(int(ids[k, 0]), float(pos[k, 0])),
                        Position(int(ids[k, 1]), float(pos[k, 1])),
                        float(d[k]),
                    )
                )
        if all(len(pool) == q for pool, q in zip(pools, quota)):
            break
    else:
        raise ValueError(f"Insufficient support after {limit} proposals: {[len(p) for p in pools]}")
    # Each bin is already in random order. Prefixes are invariant to requested size.
    times = np.random.default_rng(seq + [2]).integers(0, 3600, size=count)
    trips = tuple(Trip(*pools[order[i % bins]][i // bins], int(t)) for i, t in enumerate(times))
    return Bank(graph.digest, trips)


def requests(graph, workload, seed, maximum=4000):
    return _bank(graph, workload, seed, maximum, False)


def probes(graph, workload, seed=41001):
    return _bank(graph, workload, seed, 4096, True)
