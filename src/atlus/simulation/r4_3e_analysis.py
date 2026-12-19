"""Descriptive matched contrasts, never use development validation labels here."""

from collections import defaultdict
from itertools import combinations
from statistics import mean, median
from .r4_3e import REPORT, read, sha, dump
import json


def disagreement(v):
    """Average over six single-bank pairs and three disjoint two-bank splits."""
    if len(v) != 4:
        raise ValueError("Incomplete bank")
    one = list(combinations(v, 2))
    two = [(mean([v[0], v[i]]), mean([v[j] for j in range(1, 4) if j != i])) for i in range(1, 4)]

    def metrics(pairs):
        return dict(
            gap=mean(abs(a - b) for a, b in pairs),
            sign_flip=mean(a * b < 0 for a, b in pairs),
            ties=mean(a * b == 0 for a, b in pairs),
        )

    return metrics(one), metrics(two)


def analyze():
    manifest = json.loads((REPORT / "r4_3e_manifest.json").read_bytes())
    for name, expected in manifest["files"].items():
        if sha(REPORT / name) != expected:
            raise ValueError(name)

    def rows(key):
        return read(REPORT / f"r4_3e_{key}.csv")

    groups = {r["group"]: r for r in rows("index") if r["category"] == "train"}
    labels = {r["key"]: r for r in rows("labels")}
    data = defaultdict(list)
    reference = {}
    for p in rows("paired"):
        if p["group"] in groups and p["offered"] == "2000":
            data[p["group"]].append(p)
        elif p["group"] in groups and p["offered"] == "125":
            reference[p["group"]] = p
    stats = {}
    for x in rows("repeat"):
        i = x["group"]
        if i not in groups:
            continue
        a = [labels[p["parent"]] for p in data[i]]
        baseline = reference[i]
        (matched,) = [p for p in data[i] if p["seed"] == baseline["seed"]]
        loss = float(labels[baseline["parent"]]["prefix_area"]) - float(
            labels[matched["parent"]]["prefix_area"]
        )
        one, two = disagreement([float(p["delta"]) for p in data[i]])
        stats[i] = dict(
            delta=float(x["delta"]),
            se=float(x["se"]),
            opposite=int(x["opposite"]),
            matched_load_loss=loss,
            magnitude=abs(float(x["delta"])),
            detour=float(groups[i]["detour"]),
            **{"one_" + k: v for k, v in one.items()},
            **{"two_" + k: v for k, v in two.items()},
            **{
                k: mean(float(r[k]) for r in a)
                for k in ("access", "points", "vehicle_points", "median_route_ratio")
            },
        )
    bases = sorted({r["base"] for r in groups.values()})
    if len(groups) != 4 * len(bases) or set(groups) != set(stats):
        raise ValueError("Incomplete training families")

    def summary(ids):
        return dict(
            groups=len(ids),
            bases=len({groups[i]["base"] for i in ids}),
            means={k: mean(stats[i][k] for i in ids) for k in next(iter(stats.values()))},
            median_abs=median(stats[i]["magnitude"] for i in ids),
        )

    out = dict(all=summary(list(groups)), by={})
    for name, crossing in [("ordinary", False), ("crossing", True)]:
        ids = [i for i, r in groups.items() if (r["edit"] == "crossing") == crossing]
        out[name] = dict(
            **summary(ids),
            flips=sum(stats[i]["opposite"] for i in ids),
            large=sum(stats[i]["magnitude"] >= 2 for i in ids),
            median_load_loss=median(stats[i]["matched_load_loss"] for i in ids),
        )
    for field in ("edit", "family", "side", "share", "km"):
        out["by"][field] = {
            value: summary([i for i, r in groups.items() if r[field] == value])
            for value in sorted({r[field] for r in groups.values()})
        }
    # Width and direction are within-base contrasts. Order is between different bases.
    for field, upper in [("share", "0.3"), ("km", "20.0")]:

        def contrast(base, k):
            a = [stats[i][k] for i, r in groups.items() if r["base"] == base and r[field] == upper]
            b = [stats[i][k] for i, r in groups.items() if r["base"] == base and r[field] != upper]
            if len(a) != 2 or len(b) != 2:
                raise ValueError("Unbalanced contrast")
            return mean(a) - mean(b)

        out[field] = {}
        for k in ("access", "points", "vehicle_points", "detour"):
            diffs = [contrast(base, k) for base in bases]
            out[field][k] = dict(
                mean=mean(diffs),
                median=median(diffs),
                positive=sum(d > 0 for d in diffs),
                negative=sum(d < 0 for d in diffs),
                bases=len(diffs),
            )
    dump(REPORT / "r4_3e_analysis.json", out)
    return out


if __name__ == "__main__":
    print(analyze()["all"])
