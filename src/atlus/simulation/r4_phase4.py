"""Phase 4 registration. Train-only feasibility, no candidate fits or validation labels."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile
import numpy as np
from .geometry import table
from .ann_v2_bundle import dump, sha
from .plan_inbound_v2 import REPORT

BUNDLE = Path("dataset/outputs/r4-phase3f/r4_3f_dataset.zip")
LOCK = "8474701fea751eb55d331d2241383f065c4463facf6322258d7b394b002547ea"
PREFIX = "r4_phase4_"


def rank(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def allocation(rows):
    """Keep every base intact. Only design strata and opaque IDs affect allocation."""
    strata, owners = {}, {}
    for r in rows:
        b = r["base"]
        if r["split"] != "train" or owners.setdefault(r["group"], b) != b:
            raise ValueError("Unexpected split or shared drawing group")
        key = (r["phase"], r["family"], r["edit"])
        if strata.setdefault(b, key) != key:
            raise ValueError("Inconsistent base")

    def order(bases, salt):
        return sorted(bases, key=lambda b: (strata[b], rank("phase4", salt, b)))

    folds = {b: i % 3 for i, b in enumerate(order(strata, 0))}
    result = []
    for j in range(3):
        pool = order([b for b in strata if folds[b] != j], j + 1)
        # A systematic stride alone can pick the same edit on all stress families.
        stop = {b for b in pool[2::6] if strata[b][0] != "3f"}
        stress = [b for b in pool if strata[b][0] == "3f"]
        for i, family in enumerate(sorted({strata[b][1] for b in stress})):
            edits = sorted({strata[b][2] for b in stress})
            if len(edits) != 3:
                raise ValueError("Incomplete stress design")
            stop.add(next(b for b in stress if strata[b][1:] == (family, edits[(i + j) % 3])))
        for b in sorted(strata):
            role = "assess" if folds[b] == j else "stop" if b in stop else "fit"
            result.append(dict(fold=j + 1, base=b, role=role))
    return result


def dimensions(g):
    return [len(g[k]) for k in ("nodes", "roads", "arcs", "movements")]


def check_domain(pairs, features, labels):
    by_group = defaultdict(list)
    groups, weights = {}, Counter()
    for r in pairs:
        by_group[r["group"]].append(r)
        groups[r["group"]] = r["base"]
        weights[r["base"]] += float(r["weight"])
        a, b = features[r["parent"]], features[r["child"]]
        for k in ("km", "workload", "offered", "radius"):
            if a[k] != b[k]:
                raise ValueError("Mismatched scenario")
        for x in [a, b]:
            y = labels[x["key"]]
            q = float(y["arrived"]) / int(x["offered"])
            if not 0 <= float(y["points"]) <= float(y["vehicle_points"]) + 1e-8 <= 100 * q + 1e-7:
                raise ValueError("Inconsistent per-offer bounds")
    if any(not math.isclose(w, 1 / len(weights)) for w in weights.values()):
        raise ValueError("Unequal base weights")
    shared = set.intersection(
        *[{(x["rule"], x["workload"], x["offered"]) for x in rows} for rows in by_group.values()]
    )
    if shared != {("PFA", "inbound", "125"), ("PFA", "inbound", "2000")}:
        raise ValueError("Common support changed")
    return sorted(shared)


def summarize(pairs, features, labels):
    score = lambda k: float(labels[k]["points"])
    finish = lambda k: 100 * float(labels[k]["arrived"]) / int(features[k]["offered"])
    grouped = defaultdict(list)
    for x in pairs:
        grouped[x["base"]].append(x)

    def metric(fn):
        return float(
            np.mean(
                [
                    np.average([fn(r) for r in rows], weights=[float(r["weight"]) for r in rows])
                    for rows in grouped.values()
                ]
            )
        )

    def loss(x):
        return abs(score(x["child"]) - score(x["parent"]))

    def shift(x):
        return finish(x["child"]) - finish(x["parent"])

    return dict(
        bases=len(grouped),
        pairs=len(pairs),
        zero_change_mae=metric(loss),
        completion_zero_change_mae=metric(lambda x: abs(shift(x))),
        repeat_pairs=sum(x["se"] != "" for x in pairs),
        any_nonarrival=sum(
            any(
                float(labels[x[k]]["not_inserted"]) + float(labels[x[k]]["unfinished"]) > 0
                for k in ("parent", "child")
            )
            for x in pairs
        ),
        service_up_completion_down=sum(float(x["delta"]) > 0 and shift(x) < -1e-9 for x in pairs),
        gain_two_loss_two=sum(float(x["delta"]) >= 2 and shift(x) <= -2 for x in pairs),
        abs_delta_at_least_two=sum(loss(x) >= 2 for x in pairs),
        typical_abs_delta=float(np.median([loss(x) for x in pairs])),
    )


def main():
    if sha(BUNDLE) != LOCK:
        raise ValueError("Changed dataset")
    with zipfile.ZipFile(BUNDLE) as z:

        def read(name):
            return list(csv.DictReader(io.StringIO(z.read("train/" + name + ".csv").decode())))

        features = {x["key"]: x for x in read("inputs")}
        labels = {x["key"]: x for x in read("labels")}
        pairs = read("pairs")
        folds = allocation(pairs)
        common = check_domain(pairs, features, labels)
        graph_owner, meta = {}, {}
        ranges = []
        masks = set()
        for r in pairs:
            for k in ("parent", "child"):
                f = features[r[k]]
                key = f["graph"]
                if graph_owner.setdefault(key, r["base"]) != r["base"]:
                    raise ValueError("Graph crosses bases")
                if key not in meta:
                    g = json.loads(z.read("train/graphs/" + key + ".json"))
                    meta[key] = dimensions(g)
                    ranges.append(meta[key] + [float(f["km"]), min(a["length"] for a in g["arcs"])])
                n, roads, arcs, turns = meta[key]
                c = json.loads(z.read("train/controls/" + f["controls"] + ".json"))
                if (
                    len(c["junctions"]) != n
                    or len(c["mask"]) != turns
                    or len(c["speeds"]) != arcs
                    or len(c["priorities"]) != arcs
                ):
                    raise ValueError("Control alignment")
                masks.add((key, rank(c["mask"])))
    groups = defaultdict(list)
    groups["all"] = pairs
    for x in pairs:
        if (x["rule"], x["workload"], x["offered"]) in common:
            groups["common"].append(x)
        groups["load_" + x["offered"]].append(x)
        groups["phase_" + x["phase"]].append(x)
    for j in range(1, 4):
        ids = {r["base"] for r in folds if r["fold"] == j and r["role"] == "assess"}
        groups["assess_" + str(j)] = [x for x in pairs if x["base"] in ids]
    counts = Counter((x["fold"], x["role"]) for x in folds)
    stats = dict(
        common=common,
        folds={str(k): v for k, v in counts.items()},
        distinct_masks_by_graph=len(masks),
        graphs=len(meta),
        bounds={
            k: list(map(float, np.percentile(col, [0, 50, 100])))
            for k, col in zip(
                ("nodes", "roads", "arcs", "movements", "km", "shortest_arc_m"), zip(*ranges)
            )
        },
        unreachable_inputs=sum(float(r["no_path"]) > 0 for r in labels.values()),
        support={k: summarize(v, features, labels) for k, v in groups.items()},
    )
    if len(graph_owner) != 464 or len(folds) != 534 or len(pairs) != 757:
        raise ValueError("Unexpected scope")
    coverage = []
    for rule, workload, n in sorted(set((x["rule"], x["workload"], x["offered"]) for x in pairs)):
        rows = [x for x in pairs if (x["rule"], x["workload"], x["offered"]) == (rule, workload, n)]
        coverage.append(
            dict(
                rule=rule,
                workload=workload,
                offered=n,
                bases=len({r["base"] for r in rows}),
                pairs=len(rows),
                phases=",".join(sorted({r["phase"] for r in rows})),
            )
        )
    table(REPORT / (PREFIX + "folds.csv"), folds)
    table(REPORT / (PREFIX + "support.csv"), coverage)
    dump(REPORT / (PREFIX + "audit.json"), stats)
    print(stats["folds"], stats["bounds"], stats["distinct_masks_by_graph"])
    for k in ["all", "common", "load_4000"]:
        print(k, stats["support"][k])


if __name__ == "__main__":
    main()
