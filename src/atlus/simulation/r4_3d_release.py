"""Assemble only complete, matched groups. Never infer a split from label values."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import json

from .r4_3d_run import REPORT, registry, source, jobs, location, complete, table, digest, dump, sha
from .plan_inbound_v2 import read

STATES = ("arrived", "unfinished", "not_inserted", "unsnappable", "no_path", "coincident")
OUTCOMES = (
    "points",
    "vehicle_points",
    "access",
    "reach_given_access",
    "finish_given_route",
    "arrival_utility",
    "walk_loss",
    "backlog_share",
    "prefix_vehicle",
    "prefix_area",
    *STATES,
)
FIELDS = ("key", "graph", "controls", "km", "workload", "offered", "radius")


def check_splits(rows):
    owners = {}
    for r in rows:
        for role in ("parent", "child"):
            for k in (role, role + "_topology"):
                if owners.setdefault(r[k], r["index"]) != r["index"]:
                    raise ValueError("Shared geometry or topology between groups")
    if len({r["index"] for r in rows}) != len(rows):
        raise ValueError("Duplicate group")


def validate(r, folder):
    if not complete(r, folder):
        raise ValueError(("Incomplete group", r["index"]))
    meta = json.loads((folder / "verified.json").read_bytes())
    cases = read(folder / "cases.csv")
    graphs = json.loads((folder / "graphs.json").read_bytes())
    controls = json.loads((folder / "controls.json").read_bytes())
    if (
        set(graphs) != {r["parent"], r["child"]}
        or any(k != g["digest"] for k, g in graphs.items())
        or any(digest(p) != k for k, p in controls.items())
    ):
        raise ValueError("Input integrity")
    indexed = {}
    for x in cases:
        identity = (x["workload"], int(x["offered"]), int(x["seed"]), x["rule"], x["role"])
        if (
            identity in indexed
            or x["graph"] != r[x["role"]]
            or x["controls"] not in controls
            or x["group"] != str(r["index"])
            or x["split"] != r["split"]
            or meta["archives"][x["key"] + ".zip"] != x["archive"]
            or sum(int(x[k]) for k in STATES) != int(x["offered"])
            or not 0 <= float(x["points"]) <= float(x["vehicle_points"]) + 1e-8
            or not 0 <= float(x["vehicle_points"]) <= 100
        ):
            raise ValueError("Invalid or duplicate cell")
        indexed[identity] = x
    pairs = []
    for w, n, s, i in jobs(r):
        rule = r["alternative"] if i else "PFA"
        a, b = (indexed.pop((w, n, s, rule, role)) for role in ("parent", "child"))
        if a["direct_km"] != b["direct_km"] or a["km"] != b["km"]:
            raise ValueError("Offer drift")
        pairs.append(
            dict(
                group=r["index"],
                split=r["split"],
                edit=r["edit"],
                workload=w,
                offered=n,
                seed=s,
                rule=rule,
                parent=a["key"],
                child=b["key"],
                delta=float(b["points"]) - float(a["points"]),
                vehicle_delta=float(b["vehicle_points"]) - float(a["vehicle_points"]),
            )
        )
    if indexed:
        raise ValueError("Unexpected cell")
    return cases, pairs, graphs


def repeats(pairs, labels):
    grouped = defaultdict(list)
    for p in pairs:
        if p["workload"] == "inbound":
            grouped[p["group"], p["offered"]].append(p)
    output = []
    for (group, n), (a, b) in grouped.items():
        if a["seed"] == b["seed"]:
            raise ValueError("Repeated bank")
        deltas = a["delta"], b["delta"]

        def gap(role):
            return abs(float(labels[a[role]]["points"]) - float(labels[b[role]]["points"]))

        output.append(
            dict(
                group=group,
                offered=n,
                edit=a["edit"],
                split=a["split"],
                category=a.get("category", a["split"]),
                delta=mean(deltas),
                gap=abs(a["delta"] - b["delta"]),
                parent_gap=gap("parent"),
                child_gap=gap("child"),
                opposite=int(a["delta"] * b["delta"] < 0),
                both_two=int(min(map(abs, deltas)) >= 2),
            )
        )
    return output


def eligible_pairs(pairs, category):
    if category not in ("train", "validation"):
        raise ValueError("Development splits only")
    selected = []
    for p in pairs:
        if p["category"] == category:
            if p["split"] != category or p["edit"] == "disconnect":
                raise ValueError("Contaminated cohort")
            selected.append({k: p[k] for k in ("group", "parent", "child")})
    return selected


def main():
    rows = registry()
    check_splits(rows)
    inputs, labels, paired, coverage, index = [], {}, [], [], []
    limits = {
        r["feature"]: (float(r["real_p05"]), float(r["real_p95"]))
        for r in read(REPORT / "r4_structure.csv")
    }
    for r in rows:
        folder = location(r)
        runtime = 0
        if (folder / "review" / "verified.json").exists():
            folder = folder / "review"
            runtime = sum(
                len(v) for v in json.loads((folder / "events.json").read_bytes()).values()
            )
            if not runtime:
                raise ValueError("Missing runtime evidence")
        cases, pairs, graphs = validate(r, folder)
        warning = sum(int(x["warnings"]) for x in cases)
        category = "review" if warning or runtime else r["split"]
        g = graphs[r["parent"]]
        features = dict(
            nodes=len(g["nodes"]),
            mean_degree=2 * len(g["roads"]) / len(g["nodes"]),
            one_way_share=2 - len(g["arcs"]) / len(g["roads"]),
            mean_length_m=mean(x["length"] for x in g["roads"]),
        )
        coverage.append(
            dict(
                group=r["index"],
                family=r["family"],
                km=r["km"],
                split=r["split"],
                category=category,
                edit=r["edit"],
                warnings=warning,
                runtime=runtime,
                other_warnings=sum(int(x["other_warnings"]) for x in cases),
                inside=sum(lo <= features[k] <= hi for k, (lo, hi) in limits.items()),
                **features,
            )
        )
        index.append(
            dict(group=r["index"], folder=folder.as_posix(), marker=sha(folder / "verified.json"))
        )
        for x in cases:
            if x["key"] in labels:
                raise ValueError("Duplicate key")
            inputs.append({k: x[k] for k in FIELDS})
            labels[x["key"]] = {k: x[k] for k in ("key", *OUTCOMES)}
        paired.extend(dict(**p, category=category) for p in pairs)
    repeat = repeats(paired, labels)
    products = dict(
        inputs=inputs,
        labels=list(labels.values()),
        paired=paired,
        repeat=repeat,
        coverage=coverage,
        index=index,
        train=eligible_pairs(paired, "train"),
        validation=eligible_pairs(paired, "validation"),
    )
    files = ["r4_3d_design.json", "r4_3d_protocol.md", "r4_structure.csv"]
    for name, data in products.items():
        filename = "r4_3d_" + name + ".csv"
        table(REPORT / filename, data)
        files.append(filename)
    offered = sum(int(x["offered"]) for x in inputs)
    totals = {k: sum(int(x[k]) for x in labels.values()) for k in STATES}
    if sum(totals.values()) != offered:
        raise ValueError("Accounting")
    stats = dict(
        cases=len(labels),
        offered=offered,
        totals=totals,
        groups=dict(Counter(x["category"] for x in coverage)),
    )
    dump(
        REPORT / "r4_3d_manifest.json",
        dict(
            **stats,
            source=source(),
            release=sha(Path(__file__)),
            review=sha(Path(__file__).with_name("r4_3d_review.py")),
            files={k: sha(REPORT / k) for k in files},
        ),
    )
    print(stats)


if __name__ == "__main__":
    main()
