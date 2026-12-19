"""Paired evaluation of development data. Never opens held-out labels."""

import json
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from .phase5_transfer import MODELS, check_inputs
from .phase5_evaluate import (
    Panel,
    ROOT,
    sha,
    aggregate,
    collect,
    condition_mean,
    contrast,
    decode,
    groups,
)


def intervals(rows):
    names = sorted(rows)
    indices = np.random.default_rng(55071).integers(len(names), size=(10000, len(names)))
    result = {}
    for metric in rows[names[0]]:
        if metric in ("tp", "tn", "fp", "fn"):
            continue
        vals = np.array([rows[n][metric] for n in names])[indices]
        result[metric] = np.percentile(vals.mean(1), [2.5, 97.5]).tolist()
        if metric == "service":
            for q in (50, 90):
                result[f"p{q}"] = np.percentile(
                    np.percentile(vals, q, axis=1), [2.5, 97.5]
                ).tolist()
    return result


def coverage(data):
    out = {}
    for role, minimum in (("calibration", 6), ("confirmation", 15)):
        info = data[role]
        counts = Counter(v for city in info["cities"].values() for v in city.values())
        n = sum("candidate" in v.values() for v in info["cities"].values())
        if counts["pending"] or n != info["upper"] or n != info["candidates"]:
            raise ValueError("Unresolved coverage")
        out[role] = dict(
            cities=len(info["cities"]),
            upper=n,
            required=minimum,
            windows=dict(counts),
            sufficient=n >= minimum,
        )
    return out


def compare(by, real):
    metrics = ["service", "response", "completion", "low", "high"]
    if not real:
        metrics.append("edit")
    pairs = [(t + "T", t + k) for t in "AB" for k in "NCG"]
    pairs += [("A" + k, "B" + k) for k in "TNCG"] + [
        ("BN", "BC"),
        ("BN", "BG"),
        ("AC", "AG"),
        ("BC", "BG"),
    ]
    pairs += [(base, k) for base in ("static", "condition") if base in by for k in MODELS]
    return {a + "-" + b: {m: contrast(by[a], by[b], m) for m in metrics} for a, b in pairs}


def ranks(p, ids, y):
    result = {}
    for width in sorted({p.rows[i]["width"] for i in ids}):
        sub = [i for i in ids if p.rows[i]["width"] == width]
        for j, load in enumerate((125, 2000)):
            a, b = p.y[sub, j, 0], y[sub, j, 0]
            rho = float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None
            result[f"{width}/{load}"] = dict(
                n=len(sub),
                groups=len(set(p.group[sub])),
                rho=rho,
                ties=[len(sub) - len(np.unique(v)) for v in (a, b)],
            )
    return result


def slices(p, ids):
    strata = {}
    for fold in (1, 2, 3):
        fit, _, assess = p.split(fold)
        thresholds = np.quantile(p.x["B"][fit, 8], [1 / 3, 2 / 3])
        for i in np.intersect1d(ids, assess):
            r = p.rows[i]
            bins = dict(
                width=r["width"],
                control=r["rule"],
                family=r["family"],
                work=r["work"],
                exposure=int(np.searchsorted(thresholds, p.x["B"][i, 8])),
            )
            if r["real"]:
                bins["warnings"] = ",".join(sorted(r["flags"])) or "none"
            else:
                bins["edit"] = r["edit"]
            for k, v in bins.items():
                strata.setdefault(f"{k}/{v}", []).append(int(i))
    return strata


def summarize(p, predictions, real):
    ids = np.flatnonzero(p.profile & (p.real == real))
    strata = slices(p, ids)
    by = {key: groups(p, y, real) for key, y in predictions.items()}
    result = dict(summary={}, groups=by, paired=compare(by, real), slices=strata)
    for key, y in predictions.items():
        rows = by[key]
        stats = aggregate(rows)
        actual = 100 * (p.y[ids, 0, 1] - p.y[ids, 1, 1]) >= 10
        alert = y[ids, 0, 1] - y[ids, 1, 1] >= 10
        stats.update(
            intervals=intervals(rows),
            ranks=ranks(p, ids, y),
            missed=ids[actual & ~alert].tolist(),
            positive_groups=len(set(p.group[ids[actual]])),
            recall=stats["tp"] / int(actual.sum()) if actual.any() else None,
            precision=stats["tp"] / int(alert.sum()) if alert.any() else None,
            strata={},
        )
        for name, idx in strata.items():
            # Never split an edit pair to compute a paired statistic.
            errors = abs(y[idx, :, 0] - 100 * p.y[idx, :, 0])
            g = p.group[idx]
            means = np.stack([errors[g == v].mean(0) for v in np.unique(g)])
            stats["strata"][name] = dict(
                groups=len(means), service=float(means.mean()), loads=means.mean(0).tolist()
            )
        stats["cases"] = {str(i): y[i].tolist() for i in ids}
        result["summary"][key] = stats
    return result


def banks(p, ids):
    rows = {}
    for i in ids:
        r = p.rows[i]
        path = ROOT.parent / "r4d" / r["group"] / str(r["width"]) / "record.json"
        if sha(path) != r["key"]:
            raise ValueError("Changed development banks")
        cases = json.loads(path.read_bytes())["cases"]
        pairs = [
            sorted((v["seed"], v["points"]) for v in cases if v["load"] == load)
            for load in (125, 2000)
        ]
        if any(len(set(k for k, _ in pair)) != 2 or len(pair) != 2 for pair in pairs):
            raise ValueError("Expected two distinct banks")
        scores = np.array([[v for _, v in pair] for pair in pairs])
        np.testing.assert_allclose(scores.mean(1), 100 * p.y[i, :, 0])
        rows.setdefault(r["group"], []).append(abs(scores[:, 1] - scores[:, 0]).tolist())
    return dict(gaps=rows, mean_gap=float(np.mean([np.mean(v) for v in rows.values()])))


def main():
    p = Panel()
    check_inputs(p)
    dev = json.loads((ROOT / "development.json").read_bytes())
    if dev["signature"] != p.signature or any(dev["nominations"].values()):
        raise ValueError("Expected frozen negative nomination")
    out = dict(
        coverage=coverage(json.loads((ROOT / "coverage.json").read_bytes())),
        signature=p.signature,
        nominations=dev["nominations"],
        spread={},
        raw_digest=sha(ROOT / "transfer_raw.npz"),
    )
    ids = np.flatnonzero(p.real)
    out["banks"] = banks(p, ids)
    cv = {key: collect(p, key)[0] for key in MODELS}
    cv["static"] = np.repeat(100 * p.b["B"][:, None], 2, axis=1)
    cv["condition"] = condition_mean(p)
    for name, real in (("real", True), ("synthetic", False)):
        out[name] = summarize(p, cv, real)
        for key in cv:
            if out[name]["groups"][key] != dev["domains"][name]["groups"][key]:
                raise ValueError("Development replay mismatch")
    final = {}
    with np.load(ROOT / "transfer_raw.npz") as z:
        if str(z["signature"]) != p.signature or not np.array_equal(z["ids"], ids):
            raise ValueError("Transfer alignment")
        for key in MODELS:

            def project(raw):
                pred = np.full_like(p.y, np.nan)
                pred[ids] = 100 * decode(raw, p.b[key[0]][ids], p.profile[ids])
                return pred

            first, second = map(project, z[key])
            final[key] = project(z[key].mean(0))
            out["spread"][key] = dict(
                member_mae=[aggregate(groups(p, v, True))["service"] for v in (first, second)],
                mean_abs_gap=float(
                    np.mean(
                        [
                            abs(first[p.group == g, :, 0] - second[p.group == g, :, 0]).mean()
                            for g in set(p.group[ids])
                        ]
                    )
                ),
            )
    final["static"] = cv["static"]
    out["refit"] = summarize(p, final, True)
    target = ROOT / "comparison.json"
    target.write_text(json.dumps(out, allow_nan=False, indent=2))
    print(target, sha(target))


if __name__ == "__main__":
    main()
