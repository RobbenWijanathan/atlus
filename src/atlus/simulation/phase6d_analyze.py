"""Development-only analysis. Read fixed predictions and verified high/low bank pairs."""

import csv
import json
import numpy as np
from .phase6d_run import validate_plan, read, sha, check, OUT, A, Path, ARM, BASE, OLD
from .phase6d_stats import Cities, flip, sensitivity
from .phase6_evaluate import Panel, collect, references

FIELDS = ["low", "high", "loss", "completion", "drop", "stall"]
MODELS = "TNCG"


def endpoint(low, high):
    check(
        low["seed"] == high["seed"] and low["load"] == 125 and high["load"] == 2000,
        "Mismatched bank",
    )
    return [
        low["points"],
        high["points"],
        low["points"] - high["points"],
        high["completion"],
        int(low["completion"] - high["completion"] >= 10 - 1e-9),
        int(high["state"] == "standstill"),
    ]


def ledger():
    jobs = validate_plan()
    for p, v in read(OUT / "run_lock.json").items():
        check(sha(Path(p)) == v, "Changed replay")
    result = read(OUT / "verified.json")
    check(result["lock"] == sha(OUT / "run_lock.json"), "Replayed a different study")
    good, bad = result["good"], result["errors"]
    check(
        not set(good) & set(bad) and set(good) | set(bad) == {j["digest"] for j in jobs}, "Coverage"
    )
    old = read(A / "verified.json")
    rows = {r["key"]: r for r in read(A / "panel/index.json")["rows"] if r["real"]}
    records = []
    failed = []
    for district in read(OUT / "manifest.json"):
        k = district["key"]
        r = rows[k]
        data = {}
        for h, l in zip(*r["bank_ids"], strict=True):
            a, b = old[h], old[l]
            data[BASE, a["seed"], 125] = a
            data[BASE, b["seed"], 2000] = b
        for j in district["jobs"]:
            digest = j["digest"]
            if digest in bad:
                failed.append(
                    dict(city=district["city"], width=district["width"], job=j, error=bad[digest])
                )
                continue
            v = good[digest]
            check((v["seed"], v["load"]) == (j["seed"], j["load"]), "Job identity")
            data[j["arm"], j["seed"], j["load"]] = v
        obj = {k: val for k, val in district.items() if k != "jobs"}
        fresh = sorted({j["seed"] for j in district["jobs"] if j["cohort"] == "fresh"})
        obj["seeds"] = fresh
        for label, seeds in [("fresh", fresh), ("old", OLD)]:
            for arm in (BASE, ARM):
                if all((arm, s, l) in data for s in seeds for l in [125, 2000]):
                    obj[label + arm] = [
                        endpoint(data[arm, s, 125], data[arm, s, 2000]) for s in seeds
                    ]
        records.append(obj)
    return records, failed


def array(rows, label, arm):
    x = np.asarray([r[label + arm] for r in rows], float)
    return {name: x[:, :, i] for i, name in enumerate(FIELDS)}


def compare(rows, label):
    city = Cities([r["city"] for r in rows])
    a = array(rows, label, BASE)
    b = array(rows, label, ARM)
    results = {
        k: (flip if k in ("stall", "drop") else sensitivity)(city, a[k], b[k]) for k in FIELDS
    }
    results.update(
        cities=city.n,
        districts=len(rows),
        banks=a["high"].size,
        districts_with_switch=int(np.any(a["stall"] != b["stall"], 1).sum()),
        cities_with_switch=len(
            {r["city"] for r, m in zip(rows, np.any(a["stall"] != b["stall"], 1)) if m}
        ),
        shifts_above_two=int((abs(a["high"].mean(1) - b["high"].mean(1)) > 2).sum()),
    )
    return results


def learn(rows):
    p = Panel()
    idx = {r["key"]: i for i, r in enumerate(p.rows) if r["real"]}
    ids = [idx[r["key"]] for r in rows]
    city = Cities([r["city"] for r in rows])
    a = array(rows, "fresh", BASE)
    old = array(rows, "old", BASE)
    estimates = {k: city.variation(x) for k, x in a.items()}
    prior = references(p)["mean"][1][ids]
    estimates.update(cities=city.n, districts=len(rows), models={})
    for model in MODELS:
        y, q, _ = collect(p, model)
        y, q = y[ids], q[ids]
        values = [y[:, 0, 0], y[:, 1, 0], y[:, 0, 0] - y[:, 1, 0], y[:, 1, 1], q[:, 0], q[:, 1]]
        result = estimates["models"][model] = {}
        for i, (k, pred) in enumerate(zip(FIELDS, values)):
            stats = city.event(a[k], pred, prior[:, i - 4]) if i >= 4 else city.residual(a[k], pred)
            stats["old_mae"] = city.estimate(abs(pred - old[k].mean(1)))
            stats["mae_shift"] = city.estimate(
                abs(pred - a[k].mean(1)) - abs(pred - old[k].mean(1))
            )
            result[k] = stats
            for r, z in zip(rows, pred):
                r[model + "_" + k] = float(z)
        result["overall"] = city.estimate(
            abs(y[:, :, 0] - np.column_stack([a[k].mean(1) for k in ("low", "high")]))
        )
    for k in ("stall", "drop"):
        hist = old[k].mean(1)
        prior_hist = prior[:, int(k == "stall")]
        estimates[k]["old_frequency"] = city.event(a[k], hist, prior_hist)
        estimates[k]["original_vs_fresh"] = []
        for n in (0, 1, 2):
            mask = hist == n / 2
            if mask.any():
                weights = city.w[mask]
                estimates[k]["original_vs_fresh"].append(
                    dict(
                        original=n,
                        districts=int(mask.sum()),
                        events=int(a[k][mask].sum()),
                        total=4 * int(mask.sum()),
                        rate=float(np.average(a[k][mask].mean(1), weights=weights)),
                    )
                )
    return estimates


def main():
    rows, failed = ledger()
    baseline = [r for r in rows if "fresh" + BASE in r]
    valid = [r for r in baseline if "fresh" + ARM in r]
    original = [r for r in rows if "old" + ARM in r]
    check(baseline and valid and original, "No usable analysis")
    report = dict(
        failures=failed,
        verified=sha(OUT / "verified.json"),
        exclusions=[[r["city"], r["width"], r["excluded"]] for r in rows if "excluded" in r],
        learnability=learn(baseline),
        fresh=compare(valid, "fresh"),
        old=compare(original, "old"),
    )
    for key, subset in [
        ("fixed_states", [r for r in valid if not r["geometry"]["state_changes"]]),
        ("2.5", [r for r in valid if r["width"] == 2.5]),
        ("5", [r for r in valid if r["width"] == 5]),
        ("previous_stall", [r for r in valid if any(x[5] for x in r["oldbaseline"])]),
        ("previous_clear", [r for r in valid if not any(x[5] for x in r["oldbaseline"])]),
    ]:
        if len({r["city"] for r in subset}) >= 2:
            report[key] = compare(subset, "fresh")
    summary = []
    for row in rows:
        item = {k: v for k, v in row.items() if isinstance(v, (str, int, float))}
        for label in ["fresh", "old"]:
            for arm in (BASE, ARM):
                if label + arm in row:
                    for field, x in array([row], label, arm).items():
                        item[label + "_" + arm + "_" + field] = float(x.mean())
        if "geometry" in row:
            item["state_changes"] = row["geometry"]["state_changes"]
            item["short_before"], item["short_after"] = row["geometry"]["short"]
        summary.append(item)
    with (OUT / "districts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in summary for k in r}))
        writer.writeheader()
        writer.writerows(summary)
    (OUT / "profiles.json").write_text(json.dumps(rows, allow_nan=False))
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Valid", len(baseline), len(valid), len(original), "failed runs", len(failed))


if __name__ == "__main__":
    main()
