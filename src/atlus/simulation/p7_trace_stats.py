"""Whole-city paired analysis of queue observations across 6D demand repeats."""

from collections import defaultdict
from itertools import combinations
import json
import numpy as np
from .p7_traces import OUT, read, sha, REPORT
from .phase6d_stats import Cities
from .phase6d_proxies import auc


def overlap(a, b):
    if not (a or b):
        return None
    return len(a & b) / len(a | b)


def null(a, b, visits, rng, rep=256):
    if not (a and b):
        return 0.0 if a or b else None
    active = np.flatnonzero(visits > 0)
    if len(active) < len(b):
        return None
    # Weighted sampling without replacement by independent exponential waiting times.
    t = rng.exponential(size=(rep, len(active))) / visits[active]
    selected = active[np.argpartition(t, len(b) - 1, axis=1)[:, : len(b)]]
    both = np.isin(selected, list(a)).sum(1)
    return float(np.mean(both / (len(a) + len(b) - both)))


def spatial(sets, meta):
    rng = np.random.default_rng(81071)
    panel = OUT.parent / "r4p7/panel"
    hashes = read(panel / "index.json")["files"]
    summary = {}
    pairs = []
    for t in (1800, 3000):
        for key in sorted(sets):
            path = panel / "maps" / (key + ".npz")
            if sha(path) != hashes[key]:
                raise ValueError("Unverified features")
            with np.load(path) as z:
                visits = z["arc"][:, 22].astype("d")
            for u, v in combinations(sorted(sets[key]), 2):
                a, b = sets[key][u][t], sets[key][v][t]
                category = ["neither", "mixed", "both"][meta[u]["H"] + meta[v]["H"]]
                pairs.append(
                    dict(
                        t=t,
                        category=category,
                        city=meta[u]["city"],
                        key=key,
                        seeds=[u, v],
                        n=[len(a), len(b)],
                        common=len(a & b),
                        observed=overlap(a, b),
                        reference=null(a, b, visits, rng),
                    )
                )
        for label in ("both", "mixed", "neither"):
            rows = [r for r in pairs if r["category"] == label and r["t"] == t]
            by = defaultdict(lambda: defaultdict(list))
            for r in rows:
                if r["reference"] is not None:
                    by[r["city"]][r["key"]].append([r["observed"], r["reference"]])
            means = np.asarray(
                [np.mean([np.mean(x, 0) for x in v.values()], 0) for v in by.values()]
            )
            out = dict(
                pairs=len(rows),
                cities=len(by),
                empty=sum(r["observed"] is None for r in rows),
                missing=sum(r["observed"] is not None and r["reference"] is None for r in rows),
            )
            if len(by):
                out["observed"], out["reference"] = means.mean(0).tolist()
                gain = means[:, 0] - means[:, 1]
                out["gain"] = float(gain.mean())
                if len(by) > 1:
                    draws = np.random.default_rng(81071).choice(gain, (10000, len(by))).mean(1)
                    out["ci"] = np.percentile(draws, [2.5, 97.5]).tolist()
            summary[str(t) + label] = out
    return summary, pairs


def ranking(x, y, city):
    diff = x[:, None] - x[None, :]
    credit = (diff > 0) + 0.5 * (diff == 0)
    weights = np.vstack([city.w, city.boot])
    positive = weights * y
    negative = weights * (1 - y)
    den = positive.sum(1) * negative.sum(1)
    keep = den > 0
    return ((positive[keep] @ credit) * negative[keep]).sum(1) / den[keep]


def evaluate():
    report = read(OUT / "verified.json")
    lock = read(OUT / "lock.json")
    if (
        sha(OUT / "lock.json") != report["lock"]
        or sha(REPORT) != lock["protocol"]
        or {j["digest"] for j in lock["jobs"]} != set(report["good"]) | set(report["errors"])
    ):
        raise ValueError("Replay completeness")
    sets = defaultdict(dict)
    meta = {}
    counts = []
    for j in lock["jobs"]:
        h = j["digest"]
        if h not in report["good"]:
            continue
        rec = report["good"][h]
        path = OUT / "traces" / (h + ".npz")
        if sha(path) != rec["sha"] or j != rec["job"]:
            raise ValueError(h)
        with np.load(path) as z:
            c = z["counts"]
            road = z["road"]
        if (
            c.shape != (71, 6)
            or np.any(c[:, 2] > c[:, 1])
            or np.any(c[:, 4] > c[:, 2])
            or np.any(c[:, 5] > c[:, 4])
            or not np.array_equal(road.sum(1), c[:, 2] - c[:, 3])
        ):
            raise ValueError("Count inconsistency")
        counts.append(c)
        sets[j["key"]][j["seed"]] = {t: set(np.flatnonzero(road[t // 60])) for t in (1800, 3000)}
        meta[j["seed"]] = j
    if len(meta) != len(counts):
        raise ValueError("Duplicate seeds")
    labels = np.array([j["H"] for j in meta.values()])
    city = Cities([j["city"] for j in meta.values()])
    counts = np.stack(counts)
    if report["errors"]:
        raise ValueError("Incomplete, revise cluster weights before estimating")
    results = {}
    for t in (1800, 3000, 3600):
        scores = counts[:, t // 60].copy()
        estim = {}
        for k, i in [("instant", 1), ("persistent", 2), ("loop25", 4), ("loop3", 5)]:
            x = scores[:, i] if i < 4 else (scores[:, i] > 0).astype(int)
            a = ranking(x, labels, city)
            check = auc(x, labels, city)
            np.testing.assert_allclose(a[0], check["auc"])
            estim[k] = a
            hits = x > 0
            check.update(
                tp=int(hits @ labels),
                fp=int(hits @ (1 - labels)),
                sensitivity=float((city.w * hits) @ labels / (city.w @ labels)),
                specificity=float((city.w * ~hits) @ (1 - labels) / (city.w @ (1 - labels))),
            )
            results[str(t) + k] = check
        for k in ("instant", "persistent"):
            gain = estim["loop25"] - estim[k]
            results[str(t) + "loop25-" + k] = dict(
                gain=float(gain[0]), ci=np.percentile(gain[1:], [2.5, 97.5]).tolist()
            )
    sums, pairs = spatial(sets, meta)
    a = counts[:, :, 4] > 0
    onset = np.where(a.any(1), a.argmax(1) * 60, -1)
    out = dict(
        n=len(meta),
        positive=int(labels.sum()),
        cities=city.n,
        results=results,
        spatial=sums,
        first_loop={
            k: dict(
                n=int(mask.sum()),
                any=int((onset[mask] >= 0).sum()),
                before_half=int(((onset[mask] >= 0) & (onset[mask] <= 1800)).sum()),
            )
            for k, mask in [("stall", labels == 1), ("other", labels == 0)]
        },
        pairs=pairs,
    )
    (OUT / "analysis.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print(out["first_loop"], results["1800loop25"], sums["1800both"])


if __name__ == "__main__":
    evaluate()
