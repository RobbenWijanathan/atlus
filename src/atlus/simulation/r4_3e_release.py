"""Assemble matched base groups only. Reject incomplete, leaking or altered inputs."""

from collections import Counter
from pathlib import Path
import json
import math
from statistics import mean, stdev
from .r4_3e import (
    REPORT,
    slots,
    jobs,
    complete,
    location,
    recipe,
    table,
    read,
    sha,
    digest,
    dump,
    registry,
    source,
)
from .r4_3d_release import STATES, FIELDS, OUTCOMES, eligible_pairs
from .r4_3e_streets import detour


def effects(values):
    if len(values) != 4 or not all(map(math.isfinite, values)):
        raise ValueError("Expected four finite bank differences")
    return dict(
        delta=mean(values),
        se=stdev(values) / 2,
        min_delta=min(values),
        max_delta=max(values),
        opposite=int(min(values) < 0 < max(values)),
    )


def validate(r):
    if not complete(r):
        raise ValueError(("Incomplete group", r))
    folder = location(r)
    meta = json.loads((folder / "verified.json").read_bytes())
    graphs = json.loads((folder / "graphs.json").read_bytes())
    controls = json.loads((folder / "controls.json").read_bytes())
    if (
        len(graphs) != 2
        or any(v["digest"] != k for k, v in graphs.items())
        or any(digest(v) != k for k, v in controls.items())
    ):
        raise ValueError("Input mismatch")
    cases = read(folder / "cases.csv")
    indexed = {}
    owners = {}
    for x in cases:
        n, seed = int(x["offered"]), int(x["seed"])
        cell = (n, seed, x["role"])
        spec = dict(
            protocol=digest(source()),
            graph=x["graph"],
            controls=x["controls"],
            km=r["km"],
            workload="inbound",
            offered=n,
            seed=seed,
            radius=500,
            coverage_status="closed",
        )
        if (
            digest(spec) != x["key"]
            or any(str(v) != x[k] for k, v in spec.items())
            or x["graph"] not in graphs
            or x["controls"] not in controls
            or owners.setdefault(x["role"], x["graph"]) != x["graph"]
            or x["archive"] != meta["files"][x["key"] + ".zip"]
            or cell in indexed
            or sum(int(x[k]) for k in STATES) != n
            or any(int(x[k]) < 0 for k in STATES)
            or not 0 <= float(x["points"]) <= float(x["vehicle_points"]) + 1e-8 <= 100.000001
        ):
            raise ValueError("Invalid case")
        indexed[cell] = x
    pairs = []
    for n, seed in jobs(r):
        a, b = (indexed.pop((n, seed, k)) for k in ("parent", "child"))
        if a["direct_km"] != b["direct_km"] or a["graph"] == b["graph"]:
            raise ValueError("Broken pair")
        pairs.append(
            dict(
                offered=n,
                seed=seed,
                parent=a["key"],
                child=b["key"],
                delta=float(b["points"]) - float(a["points"]),
                vehicle_delta=float(b["vehicle_points"]) - float(a["vehicle_points"]),
            )
        )
    g = graphs[owners["parent"]]
    if len(g["nodes"]) != r["side"] ** 2 or indexed:
        raise ValueError("Incorrect graph size or case count")
    stats = detour(
        g["nodes"], ((a["u"], a["v"], g["roads"][a["road"]]["length"]) for a in g["arcs"]), r["km"]
    )
    return meta, cases, pairs, stats


def directions(g):
    """Use endpoint order, independent of arc IDs. Reject parallel links here."""
    arcs = {(a["u"], a["v"]) for a in g["arcs"]}
    if len(arcs) != len(g["arcs"]):
        raise ValueError("Parallel links in lattice")
    return arcs


def check_direction_sets(low, high):
    # Only one member of a two-way pair may disappear.
    if not high < low or any((v, u) not in high for u, v in low - high):
        raise ValueError("Flipped or deleted road")


def check_groups(index):
    known = {r[k] for r in registry() for k in ("parent_topology", "child_topology")}
    known.update(x["topology"] for x in read(REPORT / "r4_3d_scale.csv"))
    owners, variants, by_width = {}, {}, {}
    for row in index:
        for k in ("parent_topology", "child_topology"):
            key = row[k]
            if key in known or owners.setdefault(key, row["base"]) != row["base"]:
                raise ValueError("Skeleton overlap")
        match = tuple(row[k] for k in ("edge", "parent_topology", "child_topology", "split"))
        if variants.setdefault(row["base"], match) != match:
            raise ValueError("Unmatched edit or split")
        folder = Path(row["folder"])
        graphs = json.loads((folder / "graphs.json").read_bytes())
        roles = {x["role"]: x["graph"] for x in read(folder / "cases.csv")}
        for role, key in roles.items():
            by_width[row["base"], row["km"], role, row["share"]] = directions(graphs[key])
    for (base, km, role, share), low in by_width.items():
        if share == 0.10:
            check_direction_sets(low, by_width[base, km, role, 0.30])


def main():
    index, inputs, labels, paired, repeats = [], [], [], [], []
    blocked = set()
    totals = Counter()
    for i, r in enumerate(slots()):
        meta, cases, pairs, stats = validate(r)
        folder = location(r)
        a, b = meta["signatures"]
        warnings = sum(int(x["warnings"]) + int(x["runtime"]) for x in cases)
        if warnings:
            blocked.add(r["base"])
        index.append(
            dict(
                group=i,
                **r,
                folder=folder.as_posix(),
                marker=sha(folder / "verified.json"),
                warnings=warnings,
                edge="-".join(meta["edge"]),
                parent_topology=a,
                child_topology=b,
                **stats,
            )
        )
        for x in cases:
            totals.update({k: int(x[k]) for k in STATES})
            inputs.append({k: x[k] for k in FIELDS})
            labels.append({k: x[k] for k in ("key", *OUTCOMES, "median_route_ratio")})
        attrs = dict(group=i, base=r["base"], split=r["split"], edit=r["edit"])
        paired.extend(dict(**attrs, **p) for p in pairs)
        repeats.append(
            dict(**attrs, **effects([p["delta"] for p in pairs if p["offered"] == 2000]))
        )
    check_groups(index)
    if (
        len({x["key"] for x in inputs}) != 960
        or len({x["graph"] for x in inputs}) != 192
        or sum(totals.values()) != 1560000
    ):
        raise ValueError("Invalid release cardinality")
    for x in index + paired + repeats:
        x["category"] = "review" if x["base"] in blocked else x["split"]
    files = {}
    for name, rows in [
        ("inputs", inputs),
        ("labels", labels),
        ("paired", paired),
        ("index", index),
        ("repeat", repeats),
        ("train", eligible_pairs(paired, "train")),
        ("validation", eligible_pairs(paired, "validation")),
    ]:
        dest = REPORT / f"r4_3e_{name}.csv"
        table(dest.with_suffix(".partial"), rows)
        dest.with_suffix(".partial").replace(dest)
        files[dest.name] = sha(dest)
    dump(
        REPORT / "r4_3e_manifest.json",
        dict(
            recipe=recipe(),
            files=files,
            totals=totals,
            code=sha(Path(__file__)),
            metrics=sha(Path(__file__).with_name("r4_3e_streets.py")),
            blocked=sorted(blocked),
        ),
    )
    print(totals, Counter(x["category"] for x in index))


if __name__ == "__main__":
    main()
