"""Train-only reference errors and capacity diagnostics. No validation tuning."""

from collections import defaultdict, Counter
import json
from statistics import mean, median
import numpy as np
from .r4_3f_release import REPORT, read, sha, dump, Path


def uncertainty(values, seed=117):
    """Equal-base mean and paired cluster resampling, conditional on fixed predictions."""
    a = np.asarray(values, dtype=float)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Invalid observations")
    rng = np.random.default_rng(seed)
    samples = rng.choice(a, (4000, len(a))).mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(bases=len(a), mean=float(a.mean()), low=float(lo), high=float(hi))


def condition_reference(pairs, scores):
    # Leave every version of this base out of its reference prediction.
    by_condition = defaultdict(lambda: defaultdict(list))
    pooled = defaultdict(list)

    def condition(x):
        return x["rule"], x["workload"], x["offered"]

    for x in pairs:
        y = mean(scores[x[k]] for k in ("parent", "child"))
        by_condition[condition(x)][x["base"]].append(y)
        pooled[x["base"]].append(y)
    result = {}
    for x in pairs:
        candidates = by_condition[condition(x)]
        use = candidates if len(candidates) > 1 else pooled
        result[x["pair"]] = (
            mean(mean(v) for b, v in use.items() if b != x["base"]),
            len(candidates) == 1,
        )
    return result


def capacity(pairs, labels):
    out = {}
    for n in ("125", "2000", "4000"):
        selected = [p for p in pairs if p["phase"] == "3f" and p["offered"] == n]
        by_side = {}
        for role in ("parent", "child"):
            rows = [labels[x[role]] for x in selected]

            def count(key):
                return round(sum(float(x[key]) * int(x["banks"]) for x in rows))

            offered = sum(int(n) * int(x["banks"]) for x in rows)
            failed = count("unfinished") + count("not_inserted")
            by_side[role] = dict(
                offered=offered,
                missing_access=count("unsnappable"),
                unfinished=count("unfinished"),
                not_inserted=count("not_inserted"),
                arrived=count("arrived"),
                failed_fraction=failed / (count("arrived") + failed),
                any_failure=sum(
                    float(x["unfinished"]) + float(x["not_inserted"]) > 0 for x in rows
                ),
                mean_backlog=mean(float(x["backlog_share"]) for x in rows),
                mean_points=mean(float(x["points"]) for x in rows),
                prefix_vehicle=mean(float(x["prefix_vehicle"]) for x in rows),
            )
        out[n] = dict(groups=len(selected), **by_side)
    return out


def summarize():
    manifest = json.loads((REPORT / "r4_3f_manifest.json").read_bytes())
    for k, h in manifest["files"].items():
        if sha(REPORT / k) != h:
            raise ValueError(k)
    pairs = read(REPORT / "r4_3f_train_pairs.csv")
    labels = {x["key"]: x for x in read(REPORT / "r4_3f_train_labels.csv")}
    local = defaultdict(list)
    for x in read(REPORT / "r4_3f_train_local.csv"):
        local[x["pair"]].append(x)
    scores = {k: float(x["points"]) for k, x in labels.items()}
    ref = condition_reference(pairs, scores)
    results = []
    for x in pairs:
        v, fallback = ref[x["pair"]]
        cells = local[x["pair"]]
        n = int(x["offered"]) * int(x["banks"])
        local_error = sum(abs(float(c["child_sum"]) - float(c["parent_sum"])) for c in cells) / n
        results.append(
            dict(
                **x,
                score_error=mean(abs(scores[x[k]] - v) for k in ("parent", "child")),
                fallback=fallback,
                edit_error=abs(float(x["delta"])),
                local_error=local_error,
                gross=float(x["gain"]) + float(x["harm"]),
            )
        )

    def summary(rows):
        bases = defaultdict(list)
        for r in rows:
            bases[r["base"]].append(r)
        metrics = {}
        for k in ("score_error", "edit_error", "local_error", "gross", "delta"):
            values = [
                np.average(
                    [float(r[k]) for r in group], weights=[float(r["weight"]) for r in group]
                )
                for group in bases.values()
            ]
            metrics[k] = uncertainty(values)
        repeat = [x for x in rows if x["mixed"] != ""]
        return dict(
            rows=len(rows),
            bases=len(bases),
            fallback=sum(r["fallback"] for r in rows),
            repeated=len(repeat),
            mixed=sum(int(x["mixed"]) for x in repeat),
            median_abs=median(x["edit_error"] for x in rows),
            **metrics,
        )

    out = dict(
        all=summary(results),
        capacity=capacity(pairs, labels),
        code=sha(Path(__file__)),
        breakdown={},
    )
    for field in ["phase", "edit", "offered", "workload", "rule"]:
        out["breakdown"][field] = {
            k: summary([x for x in results if x[field] == k])
            for k in sorted({x[field] for x in results})
        }
    out["stress_edits"] = {
        k: summary(
            [x for x in results if x["phase"] == "3f" and x["offered"] == "4000" and x["edit"] == k]
        )
        for k in sorted({x["edit"] for x in results if x["phase"] == "3f"})
    }
    dump(REPORT / "r4_3f_analysis.json", out)
    return out


if __name__ == "__main__":
    print(summarize()["all"])
