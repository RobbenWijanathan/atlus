"""Map-only inputs for the Layer A inbound development experiment."""

from collections import defaultdict
import numpy as np
import shapely as sh

from .acquire_ann import OUT, design, selected
from .assess_geometry import read
from .geometry import REPORT, catalog, graph

ROADS = [
    "log_m",
    "chord_ratio",
    "both",
    "access",
    "start_in",
    "start_out",
    "end_in",
    "end_out",
    "start_radius_km",
    "end_radius_km",
    "shorter_than_20m",
]
MOVES = [
    "cos_angle",
    "sin_angle",
    "return_to_node",
    "log_in_m",
    "log_out_m",
    "in_degree",
    "out_degree",
]
PROBES = ["directness", "fraction_routed"]


def members():
    pilots = {r["city_id"] for r in read(REPORT / "geometry_cohort.csv") if r["pilot"] == "True"}
    rows = [r for r in read(REPORT / "ann_split_v1.csv") if r["city_id"] in pilots]
    if len(rows) != 24 or any(r["role"] != "pilot_train" for r in rows):
        raise ValueError("Wrong pilot set")
    return sorted(rows + selected(), key=lambda r: r["city_id"])


def encode(net):
    """Return one row per directed road and per legal ordered pair, including reversals."""
    starts, ends, lengths, options, heading, tail = [], [], [], [], [], []
    outgoing = defaultdict(list)
    for (raw, u, v), flags in net.arcs.items():
        line = sh.from_wkb(raw)
        points = np.asarray(line.coords)
        for rev, (a, b) in enumerate(((u, v), (v, u))):
            if not flags[rev]:
                continue
            p = points[::-1] if rev else points
            outgoing[a].append(len(starts))
            starts.append(a)
            ends.append(b)
            lengths.append(line.length)
            options.append((flags[1 - rev], flags[2]))
            heading.append(p[1] - p[0])
            tail.append(p[-1] - p[-2])
    a, b, m = map(np.asarray, (starts, ends, lengths))
    radius = np.linalg.norm(net.nodes, axis=1) / 1000
    inc = np.bincount(b, minlength=len(radius))
    out = np.bincount(a, minlength=len(radius))
    chord = np.linalg.norm(net.nodes[b] - net.nodes[a], axis=1)
    roads = np.column_stack(
        (
            np.log1p(m),
            chord / m,
            options,
            inc[a],
            out[a],
            inc[b],
            out[b],
            radius[a],
            radius[b],
            m < 20,
        )
    )
    i, j = np.array([(i, j) for i, v in enumerate(ends) for j in outgoing[v]]).T
    x, y = np.asarray(tail)[i], np.asarray(heading)[j]
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    turns = np.column_stack(
        (
            (x * y).sum(1) / denom,
            (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]) / denom,
            a[i] == b[j],
            np.log1p(m[i]),
            np.log1p(m[j]),
            inc[b[i]],
            out[b[i]],
        )
    )
    return roads.astype("f"), turns.astype("f")


def compile_inputs():
    rows = members()
    raw = {r["city_id"]: r for r in catalog()}
    probes = {
        r["city_id"]: r for r in read(REPORT / "geometry_static.csv") if r["work"] == "inbound"
    }
    ids = [r["city_id"] for r in rows]
    hashes = [raw[c]["graph_sha256"] for c in ids]
    if len(set(hashes)) != 75 or any(
        r["city_id"] not in ids and r["graph_sha256"] in hashes for r in raw.values()
    ):
        raise ValueError("Duplicate graph")
    data = dict(
        city=ids,
        group=[r["group"] for r in rows],
        role=[r["role"] for r in rows],
        fold=[int(r["outer_fold"] or 0) for r in rows],
        graph_hash=hashes,
        split=design()["split"],
        probe_names=PROBES,
    )
    summaries, static = [], []
    sets = {"road": [], "turn": []}
    for city in ids:
        _, net = graph(raw[city])
        roads, turns = encode(net)
        sets["road"].append(roads)
        sets["turn"].append(turns)
        summaries.append(
            np.r_[
                np.log1p([len(net.nodes), net.km, len(roads), len(turns)]),
                roads.mean(0),
                roads.std(0),
                turns.mean(0),
                turns.std(0),
            ]
        )
        p = probes[city]
        static.append([float(p["road_d"]), 1 - int(p["unreachable"]) / int(p["accepted"])])
    names = ["log_nodes", "log_km", "log_arcs", "log_turns"]
    for name, fields in [("road", ROADS), ("turn", MOVES)]:
        data[name] = np.concatenate(sets[name])
        data[name + "_sizes"] = list(map(len, sets[name]))
        data[name + "_names"] = fields
        names.extend(name + "_" + stat + "_" + f for stat in ("mean", "std") for f in fields)
    data.update(
        summary=np.asarray(summaries, "f"), summary_names=names, probe=np.asarray(static, "f")
    )
    np.savez_compressed(OUT / "inputs.npz", **data)


if __name__ == "__main__":
    compile_inputs()
