"""Development only. No model selection on the confirmation set."""

import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .r4p6_data import A, Panel, ROOT, decode, sha
from .phase5_evaluate import groups, aggregate
from .phase6_score import GPU


def read(p, k, f):
    task = f"B{k}{f}-71"
    folder = (ROOT / "fits" if k == "T" else GPU) / task
    hist = json.loads((folder / "history.json").read_bytes())
    path = folder / "predictions.npz"
    if hist["signature"][:2] != [p.signature, task] or sha(path) != (
        hist["files"][path.name] if k == "T" else hist["predictions"]
    ):
        raise ValueError("Receipt mismatch " + task)
    with np.load(path) as a:
        data = dict(a)
    np.testing.assert_array_equal(data["ids"], p.split(f)[2])
    if any(not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite " + task)
    return data


def collect(p, k):
    raw = np.full((p.n, 4), np.nan)
    q = np.full((p.n, 2), np.nan)
    for f in (1, 2, 3):
        z = read(p, k, f)
        idx = z["ids"]
        if np.isfinite(raw[idx]).any():
            raise ValueError("Duplicated predictions")
        raw[idx], q[idx] = z["raw"], z["risk"]
    return (
        100 * decode(raw, p.b["B"], p.profile),
        q.clip(0, 1),
        100 * decode(raw, p.b["B"], p.profile, False),
    )


def references(p):
    base = np.repeat(p.b["B"][:, None], 2, axis=1) * 100
    out = np.zeros_like(base)
    risk = np.zeros_like(p.risk)
    for f in (1, 2, 3):
        fit, _, test = p.split(f)
        for real in (True, False):
            ids = fit[(p.real[fit] == real) & p.profile[fit]]
            idx = test[(p.real[test] == real) & p.profile[test]]
            risk[idx] = p.weights(ids) @ p.risk[ids]
            for i in idx:
                for keys in [("work", "rule", "width"), ("work", "rule"), ("work",), ()]:
                    keep = np.array(
                        [j for j in ids if all(p.rows[j][a] == p.rows[i][a] for a in keys)], int
                    )
                    if len(keep):
                        out[i] = np.average(p.y[keep], axis=0, weights=p.weights(keep)) * 100
                        break
    return dict(static=(base, risk, base), mean=(out, risk, out))


def bootstrap(p, by):
    names = sorted(by)
    fold = {r["group"]: r["roles"].index("assess") for r in p.rows}
    rng = np.random.default_rng(61071)
    cols = np.array([fold[g] for g in names])
    return np.column_stack(
        [rng.choice(np.flatnonzero(cols == f), (10000, int(sum(cols == f)))) for f in range(3)]
    )


def interval(x, draws):
    x = np.asarray(x)
    return dict(
        mean=float(x.mean()),
        ci=np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist(),
        leave_one_out=[float((x.sum() - v) / (len(x) - 1)) for v in (x.max(), x.min())],
    )


def risks(p, ids, q, ref, groups_by_name, draws):
    weights = p.weights(ids)
    result = {}
    for j, key in enumerate(["drop", "standstill"]):
        y = p.risk[ids, j]
        v = q[ids, j]
        b = (v - y) ** 2 + y * (1 - y)
        prior = weights @ ((ref[ids, j] - y) ** 2 + y * (1 - y))
        counts = np.array([p.rows[i]["banks"] for i in ids])
        positive = np.rint(y * counts).astype(int)
        labels = np.concatenate([np.arange(n) < k for k, n in zip(positive, counts)])
        prob = np.repeat(v, counts)
        w = np.repeat(weights / counts, counts)
        flag = prob >= 0.2

        def ratio(a, b):
            return float(a / b) if b else None

        bins = []
        for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1.01)]:
            keep = (prob >= lo) & (prob < hi)
            bins.append(
                dict(
                    n=int(keep.sum()),
                    observed=ratio(w[keep] @ labels[keep], w[keep].sum()),
                    predicted=ratio(w[keep] @ prob[keep], w[keep].sum()),
                )
            )
        for g in groups_by_name:
            mask = p.group[ids] == g
            groups_by_name[g][key] = float(b[mask].mean())
        rates = np.array([y[p.group[ids] == g].mean() for g in sorted(groups_by_name)])[draws].mean(
            1
        )
        valid = len(np.unique(labels)) == 2
        result[key] = dict(
            brier=float(weights @ b),
            prevalence=float(w @ labels),
            reference=float(prior),
            skill=float(1 - weights @ b / prior) if prior else None,
            bins=bins,
            bootstrap_undefined=float(np.mean((rates == 0) | (rates == 1))),
            ap=float(average_precision_score(labels, prob, sample_weight=w)) if valid else None,
            auc=float(roc_auc_score(labels, prob, sample_weight=w)) if valid else None,
            tp=int(sum(flag & labels)),
            fp=int(sum(flag & ~labels)),
            fn=int(sum(~flag & labels)),
            tn=int(sum(~flag & ~labels)),
            recall=ratio(w @ (flag & labels), w @ labels),
            precision=ratio(w @ (flag & labels), w @ flag),
        )
    return result


def edits(p, ids, y, scores):
    truth = []
    for i, j in zip(ids[::2], ids[1::2], strict=True):
        a, b = p.rows[i], p.rows[j]
        if (a["side"], b["side"]) != (0, 1) or a["pair"] != b["pair"] or a["seeds"] != b["seeds"]:
            raise ValueError("Edit pairing")
        for orig, edit in zip(a["bank_ids"], b["bank_ids"], strict=True):
            truth.append(
                [scores[v]["points"] - scores[u]["points"] for u, v in zip(orig, edit, strict=True)]
            )
    target = np.array([np.mean(t) for t in truth])
    pred = (y[ids[1::2], :, 0] - y[ids[::2], :, 0]).ravel()
    eligible = np.array(
        [len(t) >= 2 and (np.all(np.array(t) > 0) or np.all(np.array(t) < 0)) for t in truth]
    ) & (abs(target) >= 0.5)
    decide = abs(pred) > 0.5
    good = np.sign(target) == np.sign(pred)
    return dict(
        total=len(pred),
        eligible=int(sum(eligible)),
        decided=int(sum(decide & eligible)),
        correct_decisions=int(sum(decide & eligible & good)),
        wrong_sign=int(sum(~good)),
        abstain=int(sum(~decide)),
        false_improvements=int(sum((pred > 0.5) & (target <= 0))),
        actual_completion_drop_gt2=int(
            sum((100 * (p.y[ids[1::2], :, 1] - p.y[ids[::2], :, 1]) < -2).ravel())
        ),
    )


def evaluate(kinds="TNCGD"):
    p = Panel()
    predictions = references(p)
    predictions.update({k: collect(p, k) for k in kinds})
    report = dict(signature=p.signature, domains={})
    scores = json.loads((A / "verified.json").read_bytes())
    for real, name in [(True, "real"), (False, "synthetic")]:
        ids = np.flatnonzero(p.profile & (p.real == real))
        by = {k: groups(p, v[0], real) for k, v in predictions.items()}
        draws = bootstrap(p, by["mean"])
        results = {}
        for k, (y, q, raw) in predictions.items():
            rows = by[k]
            r = results[k] = dict(
                summary=aggregate(rows),
                groups=rows,
                before_projection=aggregate(groups(p, raw, real)),
            )
            if k != "D":
                r["risks"] = risks(p, ids, q, predictions["mean"][1], rows, draws)
            if not real:
                r["edits"] = edits(p, ids, y, scores)
            r["intervals"] = {
                metric: interval([rows[g][metric] for g in sorted(rows)], draws)
                for metric in ("service", "completion", "bias", "edit", "drop", "standstill")
                if metric in next(iter(rows.values()))
            }
            print(
                name,
                k,
                round(r["summary"]["service"], 3),
                round(r["summary"]["bias"], 3),
                flush=True,
            )
        gains = {}
        for a, b in ("TN", "TC", "TG", "NC", "NG", "CG", "DN"):
            if a in by and b in by:
                gains[a + b] = {
                    m: interval([by[a][g][m] - by[b][g][m] for g in sorted(by[a])], draws)
                    for m in ("service", "edit", "drop", "standstill")
                    if all(m in next(iter(by[k].values())) for k in (a, b))
                }
        report["domains"][name] = dict(results=results, gains=gains)
    dest = ROOT / ("assessment-" + kinds + ".json")
    dest.with_suffix(".tmp").write_text(json.dumps(report, allow_nan=False))
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    evaluate()
