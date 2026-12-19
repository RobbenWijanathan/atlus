"""Development-only occurrence/severity decomposition with nested exposure fitting."""

import numpy as np
import json
from scipy.optimize import minimize
from scipy.special import expit
from .p7_geometry import dataset, estimate
from .p7_evaluate import ROOT, draws, old, Panel
from .p7_traces import OUT


def ridge(x, y, w, k):
    w = w / w.sum()
    z = x - w @ x[:k]
    z = z / np.sqrt(w @ (z[:k] ** 2)).clip(min=1e-7)
    xt = z[:k].T * w
    return w @ y + z[k:] @ np.linalg.solve(xt @ z[:k] + 0.1 * np.eye(z.shape[1]), xt @ (y - w @ y))


def gate(x, h, w):
    k = len(w)
    z = x - w @ x[:k]
    z = z / max(1e-7, np.sqrt(w @ (z[:k] ** 2)))
    matrix = np.c_[np.ones(len(x)), z]

    def objective(b):
        a = matrix[:k] @ b
        return float(w @ (np.logaddexp(0, a) - h * a) + 0.1 * b[1] ** 2), matrix[:k].T @ (
            w * (expit(a) - h)
        ) + [0, 0.2 * b[1]]

    fit = minimize(objective, [0.0, 0.0], jac=True, method="BFGS", tol=1e-8)
    if np.linalg.norm(fit.jac) > 1e-6:
        raise ValueError("Gate convergence")
    return expit(matrix[k:] @ fit.x), fit.x.tolist()


def run():
    p = Panel()
    data = dataset(p, np.flatnonzero(p.real))
    proxy = {
        r["key"]: r["proxy"] for r in json.loads((ROOT / "geometry.json").read_bytes())["rows"]
    }
    rows = []
    params = []
    for f in (1, 2, 3):
        fit, _, test = [ids[p.real[ids]] for ids in p.split(f)]
        ids = np.r_[fit, test]
        k = len(fit)
        w = p.weights(fit)
        x = np.c_[
            p.b["B"][ids],
            [p.rows[i]["width"] for i in ids],
            [np.log1p(np.load(p.paths[i])["arc"][:, 22].sum()) for i in ids],
        ]
        static = x[:, 0] * 100
        service = np.array([p.rows[i]["repeat_y"] for i in ids])[:, :, 1, 0] * 100
        events = np.array([p.rows[i]["repeat_risk"] for i in ids])[:, :, 1]
        h = events[:k].mean(1)
        y = service[:k] - static[:k, None]
        predicted = {"direct": np.clip(static[k:] + ridge(x, y.mean(1), w, k), 0, 100)}
        cond = []
        for state in [0, 1]:
            mask = events[:k] == state
            target = (y * mask).sum(1) / mask.sum(1).clip(min=1)
            cond.append(np.clip(static[k:] + ridge(x, target, w * mask.mean(1), k), 0, 100))
        g = np.unique(p.group[fit])
        exposure = np.full(len(ids), np.nan)
        for j in range(3):
            idx = np.isin(p.group[fit], g[j::3])
            exposure[np.flatnonzero(idx)] = estimate(p, data, fit[~idx], fit[idx])
        exposure[k:] = [proxy[p.rows[i]["key"]] for i in test]
        prob, beta = gate(exposure, h, w)
        params.append(beta)
        actual = events[k:, 2:]
        risk = {"prevalence": np.full(len(test), w @ h), "geometry": prob, "oracle": actual.mean(1)}
        for name, q in risk.items():
            predicted[name] = (1 - q) * cond[0] + q * cond[1]
        for j, i in enumerate(test):
            target = service[k + j, 2:].mean()
            info = {a + "_MAE": abs(b[j] - target) for a, b in predicted.items()}
            info.update(
                {a + "_Brier": float(np.mean((b[j] - actual[j]) ** 2)) for a, b in risk.items()}
            )
            rows.append(
                dict(
                    city=p.group[i],
                    key=p.rows[i]["key"],
                    q=prob[j],
                    obs=actual[j].mean(),
                    conditional=[v[j] for v in cond],
                    metrics=info,
                )
            )
    names = sorted(set(r["city"] for r in rows))
    assert len(names) == 32 and len({r["key"] for r in rows}) == 57
    boot = draws(p, names)
    by = {
        key: np.array([np.mean([r["metrics"][key] for r in rows if r["city"] == g]) for g in names])
        for key in rows[0]["metrics"]
    }
    gain = {
        k: old.interval(by["prevalence_" + k.split("_")[1]] - v, boot)
        for k, v in by.items()
        if not k.startswith("prevalence")
    }
    summary = {k: float(x.mean()) for k, x in by.items()}
    print(summary, gain["geometry_MAE"], gain["geometry_Brier"])
    (OUT / "mixture.json").write_text(
        json.dumps(
            dict(folds=params, summary=summary, gain=gain, rows=rows), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    run()
