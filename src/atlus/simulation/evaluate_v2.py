"""Matched evaluation over held-out development groups. Scores are in points."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from .ann_v2_bundle import open_bundle, dump, sha, POLICIES
from .ann_v2_models import BASELINES, PRIMARY_NETS, PRIMARY
from .ann_v2_train import SEEDS, experiment

WEIGHTS = np.array([1, 2, 2, 1]) / 6


def group_means(values, groups):
    groups = np.asarray(groups)
    return np.stack([values[groups == g].mean(0) for g in np.unique(groups)])


def bootstrap(base, trial):
    if len(base) != len(trial) or len(base) == 0:
        raise ValueError("Unpaired losses")
    ix = np.random.default_rng(41).integers(len(base), size=(10000, len(base)))
    a, b = base[ix].mean(1), trial[ix].mean(1)

    def interval(v):
        return np.percentile(v, [2.5, 97.5]).tolist()

    return dict(mse_gain=interval(a - b), rmse_gain=interval(np.sqrt(a) - np.sqrt(b)))


def policy_weights():
    for probs in product((0.25, 0.75), repeat=3):
        bits = np.array(list(product((0, 1), repeat=3)))
        yield np.prod(np.where(bits, probs, 1 - np.array(probs)), axis=1)


def risk_metrics(y, p, groups):
    # Compute against actual events, preserving equal parent, bank and engine weights.
    events = y[..., 1]
    valid = np.isfinite(events)
    weights = valid / np.maximum(valid.sum(4, keepdims=True), 1)
    weights /= valid.any(4, keepdims=True).sum(3, keepdims=True)
    for g in set(groups):
        mask = np.asarray(groups) == g
        weights[mask] /= mask.sum()
    weights /= weights.sum()
    est = np.broadcast_to(p[..., 1, None, None], events.shape)
    events = np.nan_to_num(events)
    bins = []
    for k in range(10):
        w = weights * (np.minimum(9, np.floor(10 * est)) == k)
        if w.sum() > 0:
            bins.append(
                dict(
                    bin=k,
                    groups=len(set(np.asarray(groups)[w.sum((1, 2, 3, 4)) > 0])),
                    prediction=float((w * est).sum() / w.sum()),
                    rate=float((w * events).sum() / w.sum()),
                )
            )
    return dict(brier=float((weights * (est - events) ** 2).sum()), bins=bins)


def metrics(y, p, groups):
    # y: map, policy, load, bank, engine, endpoint. Only engine 1 for primary.
    if (
        p.shape != (len(groups), 8, 4, 2)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Missing or invalid predictions")
    banks = y[:, :, 3, :, 0, 0] * 100
    actual = y[:, :, :, :, 0, 0] * 100
    observed = actual[:, :, :, 0].copy()
    observed[:, :, 3] = banks.mean(2)
    if not np.isfinite(observed).all():
        raise ValueError("Missing engine-one service")
    truth = observed.mean(1)
    pred = p[:, :, :, 0] * 100
    forecast = pred.mean(1)
    error = forecast - truth
    loss = group_means(error[:, 3] ** 2, groups)

    def avg(v):
        return float(group_means(v, groups).mean())

    changes = []
    for w in policy_weights():
        alt = pred[:, :, 3] @ w
        ref = forecast[:, 3]
        corr = (
            None
            if np.ptp(alt) == 0 or np.ptp(ref) == 0
            else float(np.corrcoef(rankdata(alt), rankdata(ref))[0, 1])
        )
        changes.append(
            dict(
                rank_correlation=corr,
                high_rmse=avg(((pred[:, :, 3] - observed[:, :, 3]) @ w) ** 2) ** 0.5,
            )
        )
    banks = banks.mean(1)
    worst = np.sort(np.sqrt(loss))[-int(np.ceil(len(loss) / 10)) :]
    result = dict(
        maps=len(y),
        groups=len(loss),
        high_rmse=float(np.sqrt(loss.mean())),
        low_mae=avg(abs(error[:, 0])),
        inbound_mae=avg(abs(error @ WEIGHTS)),
        high_mae=avg(abs(error[:, 3])),
        worst_decile_mean=float(worst.mean()),
        high_bias=avg(error[:, 3]),
        policy_rmse={
            k: avg((pred[:, i, 3] - observed[:, i, 3]) ** 2) ** 0.5 for i, k in enumerate(POLICIES)
        },
        noise_mse=avg((banks[:, 0] - banks[:, 1]) ** 2 / 4),
        corrected_mse=avg((forecast[:, 3] - banks[:, 0]) * (forecast[:, 3] - banks[:, 1])),
        sensitivity=changes,
        **risk_metrics(y[..., :1, :], p, groups),
        risk_all_engines=risk_metrics(y, p, groups),
    )
    return result, loss


def predictions(root, spec, rows, kind, seed):
    out = np.full((len(rows), 8, 4, 2), np.nan)
    for fold in range(1, 6):
        folder = root / f"{kind}-f{fold}-s{seed}"
        meta = json.loads((folder / "fit.json").read_bytes())
        if (
            meta["identity"] != dict(**spec, kind=kind, seed=seed, fold=fold)
            or sha(folder / "oof.npz") != meta["predictions"]
        ):
            raise ValueError("Mismatched fold result")
        with np.load(folder / "oof.npz") as f:
            expected = [i for i, r in enumerate(rows) if r["fold"] == fold]
            if (
                not expected
                or f["indices"].tolist() != expected
                or f["pred"].shape != (len(expected), 8, 4, 2)
            ):
                raise ValueError("Incomplete or mixed fold")
            out[expected] = f["pred"]
    return out


def evaluate(data, out, kinds=PRIMARY, smoke=False):
    if tuple(kinds) != PRIMARY:
        raise ValueError("R1 requires all eight candidates in registry order")
    rows = open_bundle(data, smoke=smoke)
    root = out / ("integration" if smoke else "development")
    spec = json.loads((root / "experiment.json").read_bytes())
    if spec != experiment(data, smoke, 1 if smoke else 100, 0.001):
        raise ValueError("Different evaluation bundle or training revision")
    labels = []
    for r in rows:
        with np.load(data / r["city"] / "y.npz") as f:
            labels.append(f["labels"])
    y = np.stack(labels)
    groups = np.array([r["group"] for r in rows])
    report, losses = {}, {}
    for k in kinds:
        seeds = ([71] if smoke else SEEDS) if k in PRIMARY_NETS else [0]
        fits = [predictions(root, spec, rows, k, s) for s in seeds]
        pred = np.mean(fits, axis=0)
        result, losses[k] = metrics(y, pred, groups)
        result["seed_rmse"] = {
            str(s): metrics(y, p, groups)[0]["high_rmse"] for s, p in zip(seeds, fits)
        }
        for start in (1, 49):
            subset = np.array([start <= r["order"] < start + 48 for r in rows])
            if subset.any():
                result[f"groups_{start}_{start + 47}"] = metrics(
                    y[subset], pred[subset], groups[subset]
                )[0]["high_rmse"]
        report[k] = result
    ref = min(BASELINES, key=lambda k: report[k]["high_rmse"])
    for k in kinds:
        intervals = bootstrap(losses[ref], losses[k])
        report[k]["paired_vs_reference"] = intervals
        report[k]["development_screen"] = bool(
            not smoke
            and k in PRIMARY_NETS
            and report[k]["high_rmse"] <= 0.9 * report[ref]["high_rmse"]
            and intervals["mse_gain"][0] > 0
            and report[k]["low_mae"] <= report[ref]["low_mae"] + 1
        )
    for k, control in (("route", "road"), ("cnn", "dense")):
        report[k]["paired_vs_" + control] = bootstrap(losses[control], losses[k])
    passed = [k for k in PRIMARY_NETS if report[k]["development_screen"]]
    leader = min(passed, key=lambda k: report[k]["high_rmse"], default=None)
    for k in passed:
        excess = bootstrap(losses[k], losses[leader])["rmse_gain"]
        report[k]["excess_vs_leader_95"] = excess
        report[k]["within_one_point"] = excess[1] <= 1
    dump(
        root / "evaluation.json",
        dict(
            smoke=smoke,
            reference=ref,
            results=report,
            accuracy_leader=leader,
            interpretation="Engineering checks only" if smoke else "Development selection only",
        ),
    )
    print("Evaluated", len(kinds), "models on", len(rows), "maps. Reference", ref)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=PRIMARY)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    evaluate(args.data, args.out, args.models, args.smoke)
