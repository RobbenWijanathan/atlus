"""Paired out-of-fold assessment. Refuse to compare an incomplete set or inspect reserves."""

from pathlib import Path
import json
import numpy as np
from .r4p5_data import Panel, ROOT, decode, sha

GPU = Path("dataset/outputs/colab-v2/r4p5/returned")


def collect(p, model):
    raw = np.full((p.n, 4), np.nan)
    bypass = np.full_like(raw, np.nan)
    seen = set()
    for fold in (1, 2, 3):
        folder = (ROOT / "fits" if model[1] == "T" else GPU) / f"{model}{fold}-71"
        h = json.loads((folder / "history.json").read_bytes())
        sig = h["signature"] if model[1] == "T" else h["signature"][0]
        if sig != p.signature:
            raise ValueError("Stale predictions")
        with np.load(folder / "predictions.npz") as z:
            idx = z["ids"]
            if not np.array_equal(idx, p.split(fold)[2]) or seen.intersection(idx):
                raise ValueError("Unsafe predictions")
            seen.update(idx)
            raw[idx] = z["raw"]
            if "bypass" in z.files:
                bypass[idx] = z["bypass"]
    if len(seen) != p.n:
        raise ValueError("Incomplete predictions")

    def prediction(q):
        return 100 * decode(q, p.b[model[0]], p.profile)

    return prediction(raw), prediction(bypass) if np.isfinite(bypass).all() else None


def groups(p, pred, real, subset=None):
    ids = np.flatnonzero(p.profile & (p.real == real))
    if subset is not None:
        ids = ids[np.asarray(subset)[ids]]
    results = {}
    for name in sorted(set(p.group[ids])):
        idx = ids[p.group[ids] == name]
        truth = 100 * p.y[idx]
        y = pred[idx]
        e = y - truth
        actual = truth[:, 0, 1] - truth[:, 1, 1] >= 10
        alert = y[:, 0, 1] - y[:, 1, 1] >= 10
        row = dict(
            service=abs(e[:, :, 0]).mean(),
            bias=e[:, :, 0].mean(),
            completion=abs(e[:, :, 1]).mean(),
            low=abs(e[:, 0, 0]).mean(),
            high=abs(e[:, 1, 0]).mean(),
            response=abs(e[:, 0, 0] - e[:, 1, 0]).mean(),
            tp=int(sum(actual & alert)),
            fn=int(sum(actual & ~alert)),
            fp=int(sum(~actual & alert)),
            tn=int(sum(~actual & ~alert)),
        )
        if not real:
            if any(
                p.rows[a]["pair"] != p.rows[b]["pair"]
                for a, b in zip(idx[::2], idx[1::2], strict=True)
            ):
                raise ValueError("Unpaired")
            change = y[1::2, :, 0] - y[::2, :, 0]
            target = truth[1::2, :, 0] - truth[::2, :, 0]
            row.update(
                edit=abs(change - target).mean(),
                zero=abs(target).mean(),
                regret=(target.clip(min=0) - target * (change > 0.5)).mean(),
                coverage=(abs(change) > 0.5).mean(),
            )
        results[str(name)] = row
    return results


def aggregate(rows):
    if not rows:
        return {}
    result = {}
    for k in next(iter(rows.values())):
        x = np.array([r[k] for r in rows.values()])
        result[k] = int(sum(x)) if k in ("tp", "fn", "fp", "tn") else float(x.mean())
        if k == "service":
            result.update(n=len(x), p90=float(np.percentile(x, 90)), median=float(np.median(x)))
    return result


def contrast(base, candidate, k):
    if not base or set(base) != set(candidate):
        raise ValueError("Nonmatching populations")
    x = np.array([base[g][k] - candidate[g][k] for g in sorted(base)])
    boot = np.random.default_rng(55071).choice(x, (10000, len(x))).mean(1)
    leave = (x.sum() - x) / (len(x) - 1)
    return dict(
        gain=float(x.mean()),
        ci=np.percentile(boot, [2.5, 97.5]).tolist(),
        leave_one_out=[float(leave.min()), float(leave.max())],
    )


def condition_mean(p):
    out = np.empty_like(p.y)
    for i, r in enumerate(p.rows):
        ids = p.split(r["roles"].index("assess") + 1)[0]
        ids = ids[p.profile[ids]]
        for keys in [("work", "rule", "width"), ("work", "rule"), ("work",), ()]:
            keep = np.array([j for j in ids if all(r[k] == p.rows[j][k] for k in keys)], int)
            if len(keep):
                out[i] = np.average(p.y[keep], axis=0, weights=p.weights(keep))
                break
    return 100 * out


def evaluate():
    p = Panel()
    predictions = {}
    for tier in "AB":
        for family in "TNCG":
            key = tier + family
            main, ablated = collect(p, key)
            predictions[key] = main
            if ablated is not None:
                predictions[key + "_bypass"] = ablated
    predictions["static"] = np.repeat(100 * p.b["B"][:, None], 2, axis=1)
    predictions["condition"] = condition_mean(p)
    report = dict(signature=p.signature, training="mixed" if p.mixed else "synthetic", domains={})
    for real, name in [(False, "synthetic"), (True, "real")]:
        by = {k: groups(p, v, real) for k, v in predictions.items()}
        if not by["AT"]:
            continue
        means = {k: aggregate(v) for k, v in by.items()}
        comparisons = {}
        for a, b in [
            ("AT", "AN"),
            ("BT", "BN"),
            ("BN", "BC"),
            ("BN", "BG"),
            ("AC", "AG"),
            ("AT", "AC"),
            ("AT", "AG"),
            ("BT", "BC"),
            ("BT", "BG"),
            ("BC_bypass", "BC"),
            ("BG_bypass", "BG"),
        ] + [("A" + k, "B" + k) for k in "TNCG"]:
            comparisons[a + "-" + b] = {
                k: contrast(by[a], by[b], k)
                for k in (["service", "response"] if real else ["service", "response", "edit"])
            }
        widths = {
            str(w): {
                k: aggregate(groups(p, v, real, [r["width"] == w for r in p.rows]))
                for k, v in predictions.items()
            }
            for w in sorted({r["width"] for r in p.rows if r["real"] == real})
        }
        report["domains"][name] = dict(
            summary=means, contrasts=comparisons, widths=widths, groups=by
        )
    report["nominations"] = {}
    for name, k, floor in [("real", "service", 0.5), ("synthetic", "edit", 0.1)]:
        if name not in report["domains"]:
            continue
        domain = report["domains"][name]
        table = domain["summary"]
        ref = table["BT"]
        simpler = min(table["condition"][k], table["static"][k])
        valid = []
        for m in ("BN", "BC", "BG"):
            v = table[m]
            delta = domain["contrasts"]["BT-" + m][k]
            if (
                ref["n"] >= 18
                and v[k] < simpler
                and delta["gain"] >= max(floor, 0.05 * ref[k])
                and delta["ci"][0] > 0
                and v["completion"] <= ref["completion"] + 0.5
                and v["p90"] <= ref["p90"] + 1
            ):
                valid.append((v[k], v["completion"], m))
        report["nominations"][k] = min(valid)[2] if valid else None
    from .phase5_checks import directions, accuracy, swaps

    eligible = directions(p)
    report["directions"] = {k: accuracy(p, v, eligible) for k, v in predictions.items()}
    report["swaps"] = {k: swaps(p, k, GPU) for k in ("BC", "BG")}
    target = ROOT / "development.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False, indent=2))
    tmp.replace(target)
    print("Development only", report["nominations"], sha(target))


if __name__ == "__main__":
    evaluate()
