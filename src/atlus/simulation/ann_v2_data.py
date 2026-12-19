"""Static ANN inputs for a drawing. No simulation observations or city attributes."""

from collections import defaultdict
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import numpy as np

from .demand_v2 import probes
from .geometry import BANDS
from .net_v2 import audit_network
from .policy_v2 import _tangent
from .routing_v2 import assign


ROAD = (
    "length_m",
    "chord_ratio",
    "out_x",
    "out_y",
    "in_x",
    "in_y",
    "radius_start",
    "radius_end",
    "upstream_degree",
    "downstream_degree",
    "reciprocal",
    "accessible",
    "lanes",
    "kmh",
    "priority",
    "storage",
    "bridge",
    "probe_flow",
)
TURN = (
    "sin",
    "cos",
    "return",
    "priority",
    "signal",
    "yield_right",
    "stop",
    "green_start_s",
    "green_s",
    "yellow_s",
    "all_red_s",
    "green_share",
    "cycle_s",
    "probe_flow",
)
ROUTE = (
    "direct_m",
    "length_m",
    "unreachable",
    "depart_frac",
    "arrival_frac",
    "free_s",
    "turn_count",
    "directness",
    "weight",
)
CONTEXT = ("load_ratio", "log_load", *BANDS, "reachable", "top_one_pct", "concentration")


@dataclass(frozen=True)
class GraphBatch:
    # Dense attributes and all incidence arrays are local to this batch.
    xy: np.ndarray
    centerline: np.ndarray
    shape_ptr: np.ndarray
    ends: np.ndarray
    road: np.ndarray
    movement: np.ndarray  # allowed only, each row contains two directed road IDs
    turn: np.ndarray
    conflicts: np.ndarray  # (movement, other movement, must yield to other)
    paths: np.ndarray
    path_ptr: np.ndarray
    turns: np.ndarray
    turn_ptr: np.ndarray
    route: np.ndarray
    context: np.ndarray
    offsets: np.ndarray  # cumulative nodes, roads, movements, routes per drawing


def _control(path, graph, policy, pairs):
    programs = audit_network(graph, policy, path)
    root = ET.parse(path)
    by_lane = defaultdict(list)
    for c in root.iter("connection"):
        a, b = c.get("from"), c.get("to")
        if not a.startswith(":") and not b.startswith(":"):
            by_lane[a + "_0"].append(pairs[int(a[1:]), int(b[1:])])
    # SUMO junction link order follows incLanes and then connection order.
    # Request bits are right-to-left. A response bit says the row yields.
    edges = []
    assigned = set()
    for junction in root.iter("junction"):
        if junction.get("id").startswith(":"):
            continue
        order = [i for lane in junction.get("incLanes").split() for i in by_lane[lane]]
        reqs = junction.findall("request")
        if len(order) != len(reqs) or len(set(order)) != len(order):
            raise ValueError("Ambiguous junction request ordering")
        for k, r in enumerate(reqs):
            foes = r.get("foes")[::-1]
            response = r.get("response")[::-1]
            if int(r.get("index")) != k or len(foes) != len(order) or len(response) != len(order):
                raise ValueError("Invalid junction response")
            assigned.add(order[k])
            for idx, flag in enumerate(foes):
                if flag == "1":
                    edges.append((order[k], order[idx], int(response[idx])))
                elif response[idx] == "1":
                    raise ValueError("Response outside conflict set")
    if assigned != set(pairs.values()):
        raise ValueError("Missing intersection rules")
    return programs, np.asarray(edges, dtype=np.int64).reshape(-1, 3)


def _phase(signature, cycle):
    if not signature:
        return (0.0,) * 6
    start = next(i for i, (_, s) in enumerate(signature) if s == "G")
    green, yellow, clear = (signature[start + i][0] for i in range(3))
    return sum(t for t, _ in signature[:start]), green, yellow, clear, green / cycle, cycle


def _paths(graph, bank, ledger, pairs, speeds, load):
    if len(bank.trips) != len(ledger.routes) or not bank.trips:
        raise ValueError("Incomplete probe bank")
    rows, paths, turns = [], [], []
    ptr, mptr = [0], [0]
    weight = load / len(bank.trips)
    for trip, path in zip(bank.trips, ledger.routes):
        if path is None:
            rows.append((trip.direct, 0, 1, 0, 0, 0, 0, 0, weight))
        else:
            indices = path.arcs
            first, last = indices[0], indices[-1]
            arcs = graph.arcs
            paths.extend(indices)
            turns.extend(pairs[a, b] for a, b in zip(indices, indices[1:]))
            seconds = math.fsum(arcs[i].length * 3.6 / speeds[i] for i in indices)
            seconds -= path.depart_m * 3.6 / speeds[first]
            seconds -= (arcs[last].length - path.arrival_m) * 3.6 / speeds[last]
            rows.append(
                (
                    trip.direct,
                    path.metres,
                    0,
                    path.depart_m / arcs[first].length,
                    path.arrival_m / arcs[last].length,
                    seconds,
                    len(indices) - 1,
                    trip.direct / path.metres,
                    weight,
                )
            )
        ptr.append(len(paths))
        mptr.append(len(turns))
    return (
        np.asarray(paths, np.int64),
        np.asarray(ptr),
        np.asarray(turns, np.int64),
        np.asarray(mptr),
        np.asarray(rows, np.float32),
    )


class ProbeCache:
    """One drawing and workload per cache, shared across speed and signal policies."""

    def __init__(self, graph, workload):
        self.key = graph.digest, workload
        self.bank = probes(graph, workload)
        self._ledgers = {}

    def get(self, graph, policy, workload):
        if self.key != (graph.digest, workload) or graph.digest != policy.graph_hash:
            raise ValueError("Foreign probe bank")
        mask = policy.movement_mask
        if mask not in self._ledgers:
            self._ledgers[mask] = assign(graph, mask, self.bank)
        return self.bank, self._ledgers[mask]


def pack(graph, policy, workload, load, network, *, cache=None):
    """Policy and static netconvert output must belong to this canonical graph."""
    if graph.digest != policy.graph_hash or workload not in BANDS or load <= 0:
        raise ValueError("Invalid graph, workload or load")
    pairs = {
        pair: i
        for i, pair in enumerate(
            pair for pair, ok in zip(graph.movements, policy.movement_mask) if ok
        )
    }
    programs, conflicts = _control(network, graph, policy, pairs)
    bank, ledger = (cache or ProbeCache(graph, workload)).get(graph, policy, workload)
    paths, ptr, turns, mptr, route = _paths(graph, bank, ledger, pairs, policy.speeds_kmh, load)
    weight = load / len(route)
    flow = np.bincount(paths, minlength=len(graph.arcs)) * weight
    by_turn = np.bincount(turns, minlength=len(pairs)) * weight
    xy = np.asarray(graph.nodes)
    features, points, shape_ptr = [], [], [0]
    for i, a in enumerate(graph.arcs):
        r = graph.roads[a.road]
        line = r.points[::-1] if a.reverse else r.points
        points.extend(line)
        shape_ptr.append(len(points))
        u, v = xy[a.u], xy[a.v]
        tx, ty = _tangent(line[::-1])
        features.append(
            (
                a.length,
                np.linalg.norm(v - u) / a.length,
                *_tangent(line),
                -tx,
                -ty,
                np.linalg.norm(u) / graph.frame.half_m,
                np.linalg.norm(v) / graph.frame.half_m,
                len(graph.incoming[a.u]),
                len(graph.outgoing[a.v]),
                len(r.arcs) > 1,
                r.access,
                1,
                policy.speeds_kmh[i],
                policy.priorities[i],
                a.length / 7.5,
                r.level,
                flow[i],
            )
        )
    movement = []
    for (i, j), angle in zip(graph.movements, policy.layout.angles):
        if (i, j) not in pairs:
            continue
        a, b = graph.arcs[i], graph.arcs[j]
        reversal = a.road == b.road or (a.u == b.v and abs(angle) >= 150)
        kind = policy.junctions[a.v]
        phase = _phase(programs.get((f"e{i}", f"e{j}")), policy.cycle)
        movement.append(
            (
                math.sin(math.radians(angle)),
                math.cos(math.radians(angle)),
                reversal,
                kind == "priority",
                kind == "traffic_light",
                kind == "right_before_left",
                kind == "priority_stop",
                *phase,
                by_turn[pairs[i, j]],
            )
        )
    shares = flow / max(flow.sum(), 1e-12)
    top = np.sort(shares)[-math.ceil(0.01 * len(shares)) :].sum()
    context = [
        load / 4000,
        math.log(load),
        *(workload == k for k in BANDS),
        1 - route[:, 2].mean(),
        top,
        shares @ shares,
    ]
    item = GraphBatch(
        xy,
        np.asarray(points),
        np.asarray(shape_ptr),
        np.asarray([(a.u, a.v) for a in graph.arcs]),
        np.asarray(features, np.float32),
        np.asarray(list(pairs), np.int64).reshape(-1, 2),
        np.asarray(movement, np.float32).reshape(-1, len(TURN)),
        conflicts,
        paths,
        ptr,
        turns,
        mptr,
        route,
        np.asarray([context], np.float32),
        np.array([[0, 0, 0, 0], [len(xy), len(features), len(pairs), len(route)]]),
    )
    validate(item)
    return item


def validate(x):
    if (
        x.ends.shape != (len(x.road), 2)
        or x.movement.shape != (len(x.turn), 2)
        or x.conflicts.shape != (len(x.conflicts), 3)
        or not np.isfinite(x.centerline).all()
        or not np.isfinite(x.xy).all()
    ):
        raise ValueError("Invalid geometry")
    for data, names in ((x.road, ROAD), (x.turn, TURN), (x.route, ROUTE), (x.context, CONTEXT)):
        if data.shape != (len(data), len(names)) or not np.isfinite(data).all():
            raise ValueError("Invalid attributes")
    if (
        x.offsets.shape != (len(x.context) + 1, 4)
        or np.any(x.offsets[0])
        or np.any(np.diff(x.offsets, axis=0) < 0)
        or list(x.offsets[-1]) != list(map(len, (x.xy, x.road, x.turn, x.route)))
    ):
        raise ValueError("Invalid graph boundaries")
    for indices, ptr, n in (
        (x.paths, x.path_ptr, len(x.route)),
        (x.turns, x.turn_ptr, len(x.route)),
        (x.centerline, x.shape_ptr, len(x.road)),
    ):
        if len(ptr) != n + 1 or ptr[0] or ptr[-1] != len(indices) or np.any(np.diff(ptr) < 0):
            raise ValueError("Invalid ragged offsets")
    count = np.diff(x.path_ptr)
    if (
        np.any(np.maximum(count - 1, 0) != np.diff(x.turn_ptr))
        or np.any((count == 0) != (x.route[:, 2] == 1))
        or np.any(np.diff(x.shape_ptr) < 2)
    ):
        raise ValueError("Route or centerline lengths")
    nodes, roads, moves, trips = [
        np.repeat(np.arange(len(x.context)), sizes) for sizes in np.diff(x.offsets, axis=0).T
    ]
    for indices, owner, want in (
        (x.ends, nodes, roads[:, None]),
        (x.movement, roads, moves[:, None]),
        (x.paths, roads, np.repeat(trips, count)),
        (x.turns, moves, np.repeat(trips, np.diff(x.turn_ptr))),
    ):
        if np.any(indices < 0) or np.any(indices >= len(owner)) or np.any(owner[indices] != want):
            raise ValueError("Foreign or invalid index")
    c = x.conflicts[:, :2]
    if (
        np.any(c < 0)
        or np.any(c >= len(moves))
        or np.any(moves[c[:, 0]] != moves[c[:, 1]])
        or np.any(x.ends[x.movement[c[:, 0], 0], 1] != x.ends[x.movement[c[:, 1], 0], 1])
    ):
        raise ValueError("Invalid conflict")
    if (
        np.any(x.ends[x.movement[:, 0], 1] != x.ends[x.movement[:, 1], 0])
        or np.any(x.xy[x.ends[:, 0]] != x.centerline[x.shape_ptr[:-1]])
        or np.any(x.xy[x.ends[:, 1]] != x.centerline[x.shape_ptr[1:] - 1])
    ):
        raise ValueError("Wrong direction")
    keep = np.ones(len(x.paths), bool)
    keep[x.path_ptr[1:][count > 0] - 1] = False
    index = np.flatnonzero(keep)
    if not np.array_equal(
        x.movement[x.turns], np.column_stack([x.paths[index], x.paths[index + 1]])
    ):
        raise ValueError("Path includes a forbidden movement")


def collate(items):
    """Disjoint union. Shift each index only in its own coordinate system."""
    if not items:
        raise ValueError("Empty batch")
    for x in items:
        validate(x)
    offsets = np.vstack(
        [np.zeros(4, dtype=np.int64), *[np.diff(x.offsets, axis=0) for x in items]]
    ).cumsum(axis=0)
    base = np.vstack([np.zeros(4, dtype=np.int64), *[x.offsets[-1] for x in items]]).cumsum(axis=0)

    def join(key):
        return np.concatenate([getattr(x, key) for x in items])

    def shifted(key, col):
        return np.concatenate([getattr(x, key) + offset[col] for x, offset in zip(items, base)])

    def ptr(key):
        return np.r_[0, np.concatenate([np.diff(getattr(x, key)) for x in items])].cumsum()

    conflicts = np.concatenate(
        [x.conflicts + [offset[2], offset[2], 0] for x, offset in zip(items, base)]
    )
    batch = GraphBatch(
        join("xy"),
        join("centerline"),
        ptr("shape_ptr"),
        shifted("ends", 0),
        join("road"),
        shifted("movement", 1),
        join("turn"),
        conflicts,
        shifted("paths", 1),
        ptr("path_ptr"),
        shifted("turns", 2),
        ptr("turn_ptr"),
        join("route"),
        join("context"),
        offsets,
    )
    validate(batch)
    return batch
