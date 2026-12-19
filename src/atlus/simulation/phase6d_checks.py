"""Independent receipt and moment checks. Bounds are sensitivity analyses, not imputations."""

from collections import Counter
import json
from pathlib import Path
import numpy as np
from .phase6d_run import OUT, A, BASE, ARM, sha, read, check, validate_plan
from .phase6d_stats import Cities, ratio


def verify_scores():
    new = read(OUT / "verified.json")
    old = read(A / "verified.json")
    rows = [r for r in read(A / "panel/index.json")["rows"] if r["real"]]
    jobs = validate_plan()
    checked = 0
    for j in jobs:
        h = j["digest"]
        if h in new["errors"]:
            continue
        check(sha(OUT / "banks" / (h + ".zip")) == new["good"][h]["sha"], "Changed result")
        checked += 1
    for r in rows:
        for load in r["bank_ids"]:
            for h in load:
                check(sha(A / "banks" / (h + ".zip")) == old[h]["sha"], "Baseline drift")
    return dict(new=checked, old=4 * len(rows), failed=len(new["errors"]))


def sensitivity(rows):
    # Allow every missing district to switch on zero through all fresh banks.
    c = Cities([r["city"] for r in rows])
    available = np.array(["fresh" + BASE in r and "fresh" + ARM in r for r in rows])
    x = np.array(
        [np.asarray(r["fresh" + BASE])[:, 5] if "fresh" + BASE in r else np.zeros(4) for r in rows]
    )
    y = np.array(
        [np.asarray(r["fresh" + ARM])[:, 5] if "fresh" + ARM in r else np.zeros(4) for r in rows]
    )
    w = c.w * available
    missing = float(1 - w.sum())
    change = float(w @ abs(x - y).mean(1))
    net = float(w @ (y - x).mean(1))
    # If an original rate is observed in the missing district, bound the change more tightly.
    base_only = np.array(["fresh" + BASE in r and "fresh" + ARM not in r for r in rows])
    known = float((c.w * base_only) @ x.mean(1))
    unobserved = float(c.w @ (~(available | base_only)))
    return dict(
        missing_weight=missing,
        switch_range=[change, change + missing],
        net_range=[net - known - unobserved, net - known + missing],
    )


def independent(rows, analysis):
    use = [r for r in rows if "fresh" + BASE in r]
    c = Cities([r["city"] for r in use])
    w = c.w
    a = np.array([r["fresh" + BASE] for r in use])
    summaries = {}
    for j, k in enumerate(["low", "high", "loss", "completion", "drop", "stall"]):
        x = a[:, :, j]
        data = analysis["learnability"]
        observed = data[k]
        pair = [(i, l) for i in range(4) for l in range(i)]
        var = np.mean([(x[:, i] - x[:, l]) ** 2 / 2 for i, l in pair], 0)
        np.testing.assert_allclose(w @ var, observed["within"]["mean"], atol=1e-10)
        diagonal = np.mean([x[:, i] * x[:, l] for i, l in pair], 0)
        mean = x.mean(1)
        total = w @ diagonal
        grand = sum(
            w[i] * w[l] * (diagonal[i] if i == l else mean[i] * mean[l])
            for i in range(len(w))
            for l in range(len(w))
        )
        np.testing.assert_allclose(total - grand, observed["between"], atol=1e-9)
        by = {}
        for model in "TNCG":
            pred = np.array([r[model + "_" + k] for r in use])
            err = x - pred[:, None]
            residual = np.mean([err[:, i] * err[:, l] for i, l in pair], 0)
            res = data["models"][model][k]
            np.testing.assert_allclose(w @ residual, res["expected_mse"]["mean"], atol=1e-9)
            by[model] = dict(
                noise_fraction_four=ratio(w @ var / 4, res["mse"]["mean"]),
                noise_fraction_two=ratio(w @ var / 2, w @ residual + w @ var / 2),
                expected_rmse=float(np.sqrt(w @ residual)) if w @ residual >= 0 else None,
            )
        summaries[k] = by
    return summaries


def risk_groups(rows):
    out = {}
    for state in ["never", "sometimes", "always"]:
        use = [
            r
            for r in rows
            if "freshbaseline" in r
            and ["never", "sometimes", "sometimes", "sometimes", "always"][
                int(sum(x[5] for x in r["freshbaseline"]))
            ]
            == state
        ]
        out[state] = dict(districts=len(use), cities=len({r["city"] for r in use}))
        if use:
            # Preserve the per-district weights used in the full sample.
            n = Counter(r["city"] for r in rows if "freshbaseline" in r)
            weights = np.array([1 / n[r["city"]] / len(n) for r in use])
            out[state]["weight"] = float(weights.sum())
            for m in "TNCG":
                err = np.array(
                    [r[m + "_high"] - np.mean([x[1] for x in r["freshbaseline"]]) for r in use]
                )
                out[state][m] = dict(
                    mae=float(np.average(abs(err), weights=weights)),
                    bias=float(np.average(err, weights=weights)),
                )
    return out


def main():
    rows = read(OUT / "profiles.json")
    report = read(OUT / "analysis.json")
    result = dict(
        coverage=verify_scores(),
        bounds=sensitivity(rows),
        errors=independent(rows, report),
        groups=risk_groups(rows),
    )
    (OUT / "checks.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(result["coverage"], result["bounds"])


if __name__ == "__main__":
    main()
