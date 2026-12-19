"""Frozen paired R2 development analysis. Never accept partial jobs as evidence."""

import json
import numpy as np
from sklearn.metrics import average_precision_score

from .ann_v2_bundle import dump, open_bundle
from .ann_v2_r2_train import SEEDS, CELLS, key, verified, experiment
from .evaluate_v2 import metrics, bootstrap, group_means


def factorial(loss):
    base, a, b, ab = (loss[k] for k in CELLS)
    gains = {
        "local_load": (base - a + b - ab) / 2,
        "supervision": (base - b + a - ab) / 2,
        "interaction": a + b - base - ab,
    }
    ix = np.random.default_rng(41).integers(len(base), size=(10000, len(base)))
    return {
        k: dict(
            mse_gain=float(v.mean()), interval95=np.percentile(v[ix].mean(1), [2.5, 97.5]).tolist()
        )
        for k, v in gains.items()
    }


def road_metrics(actual, forecast, constant):
    # Driver one. Equal samples within high load, equal policies and loads.
    scores, correlations, ap, prevalence = [], [], [], []
    for p in range(8):
        for q in range(4):
            banks = []
            for b in range(2 if q == 3 else 1):
                y = actual[p, q, b, 0]
                mask = np.isfinite(y)
                if not mask.any():
                    raise ValueError("Empty observed road set")
                a, z = y[mask], forecast[p, q, mask]
                banks.append([np.mean((z - a) ** 2), np.mean((constant[p, q] - a) ** 2)])
                if q == 3:
                    if np.ptp(a) > 0 and np.ptp(z) > 0:
                        correlations.append(float(np.corrcoef(a, z)[0, 1]))
                    event = a > 0.8
                    prevalence.append(float(event.mean()))
                    if event.any() and not event.all():
                        ap.append(float(average_precision_score(event, z)))
            scores.append(np.mean(banks, 0))
    errors = np.asarray(scores).reshape(8, 4, 2)
    return dict(
        mse=float(errors.mean((0, 1))[0]),
        high_mse=float(errors[:, 3, 0].mean()),
        high_constant=float(errors[:, 3, 1].mean()),
        correlation=float(np.mean(correlations)) if correlations else None,
        average_precision=float(np.mean(ap)) if ap else None,
        prevalence=float(np.mean(prevalence)),
        undefined_ap=16 - len(ap),
        undefined_correlation=16 - len(correlations),
    )


def local_scores(data, rows, folders, groups):
    constants = []
    for r in rows:
        with np.load(data / r["city"] / "y.npz") as z:
            h = z["halted"][:, :, :, 0]
            means = np.empty((8, 4))
            means[:, :3] = np.nanmean(h[:, :3, 0], -1)
            means[:, 3] = np.nanmean(h[:, 3], -1).mean(1)
            constants.append(means)
    folds = np.array([r["fold"] for r in rows])
    reports = []
    for i, r in enumerate(rows):
        keep = folds != r["fold"]
        constant = group_means(np.asarray(constants)[keep], groups[keep]).mean(0)
        with np.load(data / r["city"] / "y.npz") as z:
            actual = z["halted"]
        values = []
        for path in folders[r["fold"]]:
            with np.load(path / "oof.npz") as z:
                h = z[f"h{i}"]
                if (
                    h.shape != (8, 4, actual.shape[-1])
                    or not np.isfinite(h).all()
                    or h.min() < 0
                    or h.max() > 1
                ):
                    raise ValueError("Invalid auxiliary predictions")
                values.append(h)
        reports.append(road_metrics(actual, np.mean(values, 0), constant))
    summary = {}
    for k in reports[0]:
        if k.startswith("undefined"):
            summary[k] = sum(r[k] for r in reports)
        else:
            a = np.array([r[k] if r[k] is not None else np.nan for r in reports])
            keep = np.isfinite(a)
            summary[k] = float(group_means(a[keep], groups[keep]).mean()) if keep.any() else None
    return dict(summary=summary, per_map=reports)


def assess(rows, y, models, exposure):
    groups = np.array([r["group"] for r in rows])

    def gm(x):
        return group_means(x, groups)

    banks = y[:, :, 3, :, 0, 0] * 100
    high = banks.mean(2)
    low = y[:, :, 0, 0, 0, 0] * 100
    order = np.argsort(gm(exposure))
    n = len(order) // 4
    losses, report = {}, {}
    for k, runs in models.items():
        z = runs.mean(0)
        m, losses[k] = metrics(y, z, groups)
        m["seed_rmse"] = [metrics(y, v, groups)[0]["high_rmse"] for v in runs]
        pred = z[..., 0] * 100
        diff = pred[:, :, 3] - high
        drop = (pred[:, :, 0] - pred[:, :, 3]).mean(1)
        m["drop_rmse"] = float(np.sqrt(gm((drop - (low - high).mean(1)) ** 2).mean()))
        m["drop_sd"] = float(np.sqrt(gm((drop - gm(drop).mean()) ** 2).mean()))
        signed = gm((pred[:, :, 3] - banks[:, :, 1]).mean(1))
        m["exposure_bias_gap"] = float(signed[order[-n:]].mean() - signed[order[:n]].mean())
        m["map_errors"] = diff.mean(1).tolist()
        m["control_rmse"] = [
            float(np.sqrt(gm(d.mean(1) ** 2).mean())) for d in np.split(diff, 2, 1)
        ]
        m["fold_rmse"] = []
        for f in range(1, 6):
            mask = np.array([r["fold"] == f for r in rows])
            m["fold_rmse"].append(
                float(np.sqrt(group_means(diff[mask].mean(1) ** 2, groups[mask]).mean()))
            )
        report[k] = m
    ref = report["trees"]
    for k in CELLS:
        a = report[k]
        a["paired"] = {b: bootstrap(losses[b], losses[k]) for b in ("trees", "cnn", "00")}
        a["screen"] = bool(
            a["high_rmse"] <= 0.9 * ref["high_rmse"]
            and a["paired"]["trees"]["mse_gain"][0] > 0
            and a["low_mae"] <= ref["low_mae"] + 1
        )
    return dict(
        models=report,
        primary_pass=report["11"]["screen"],
        factorial=factorial(losses),
        cities=[r["city"] for r in rows],
        scope="Inbound development only",
    )


def evaluate(data, assets, out):
    spec = experiment(data, assets)
    if spec != json.loads((out / "experiment.json").read_bytes()):
        raise ValueError("Foreign or integration results")
    rows = open_bundle(data)
    y = np.stack([np.load(data / r["city"] / "y.npz")["labels"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    with np.load(assets / "reference.npz") as z:
        models = {("00" if k == "road" else k): z[k] for k in z.files}
    local = {}
    for cell in CELLS[1:]:
        runs = np.full_like(models["00"], np.nan)
        folders = {}
        for fold in range(1, 6):
            idx = [i for i, r in enumerate(rows) if r["fold"] == fold]
            folders[fold] = []
            for j, seed in enumerate(SEEDS):
                path = out / key(cell, fold, seed)
                verified(path, dict(spec, kind="r2_" + cell, fold=fold, seed=seed))
                with np.load(path / "oof.npz") as z:
                    p = z["pred"]
                    if (
                        z["indices"].tolist() != idx
                        or p.shape != (len(idx), 8, 4, 2)
                        or not np.isfinite(p).all()
                        or p.min() < 0
                        or p.max() > 1
                    ):
                        raise ValueError("Invalid held-out data")
                    runs[j, idx] = p
                folders[fold].append(path)
        models[cell] = runs
        if cell[1] == "1":
            local[cell] = local_scores(data, rows, folders, groups)
    exposure = json.loads((assets / "exposure.json").read_bytes())
    result = assess(rows, y, models, np.array([exposure[r["city"]] for r in rows]))
    result.update(road=local, experiment=spec)
    dump(out / "evaluation.json", result)
    return result
