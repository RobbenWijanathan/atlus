"""Descriptive blends of archived out-of-fold errors. Never used for model selection."""

import json
import numpy as np

from .ann_v2_bundle import open_bundle
from .ann_v2_r3_colab import BASE, DATA, REPORT, digest, saved
from .ann_v2_r3_results import read_prediction
from .evaluate_v2 import group_means
from .geometry import table


def compare(a, b, groups):
    """a and b are map-level residuals in points. Weight metropolitan groups equally."""
    if a.shape != b.shape or a.shape != (len(groups),) or not np.isfinite([a, b]).all():
        raise ValueError("Expected paired, finite errors")
    aa, bb, ab, delta = group_means(np.stack([a * a, b * b, a * b, (a - b) ** 2], 1), groups).mean(
        0
    )
    w = np.clip((aa - ab) / delta, 0, 1) if delta > 0 else 0.0

    def rmse(weight):
        return np.sqrt(group_means(((1 - weight) * a + weight * b) ** 2, groups).mean())

    loss = group_means(a * a - ((a + b) / 2) ** 2, groups)
    ix = np.random.default_rng(41).integers(len(loss), size=(10000, len(loss)))
    lo, hi = np.percentile(loss[ix].mean(1), [2.5, 97.5])
    return dict(
        maps=len(a),
        groups=len(loss),
        tree=rmse(0),
        neural=rmse(1),
        equal_mix=rmse(0.5),
        mse_gain_low=lo,
        mse_gain_high=hi,
        oracle_neural_weight=w,
        oracle_rmse=rmse(w),
    )


def main():
    root = BASE / "returned"
    plan = json.loads((BASE / "transfer/plan.json").read_bytes())
    design = REPORT / "ann_v2_r3_design.json"
    ref = BASE.parent / "r2/reference.npz"
    if (
        digest(design) != plan["experiment"]["design"]
        or digest(ref) != json.loads(design.read_bytes())["sha256"]["r1_reference"]
        or digest(DATA / "manifest.json") != plan["experiment"]["manifest"]
    ):
        raise ValueError("Reference changed")
    records = saved(root, plan)
    rows = open_bundle(DATA)
    y = np.stack([np.load(DATA / r["city"] / "y.npz")["labels"] for r in rows])
    truth = y[:, :, 3, :, 0, 0].astype(float).mean((1, 2)) * 100
    with np.load(ref) as z:
        err = {
            k: z[k].astype(float).mean(0)[:, :, 3, 0].mean(1) * 100 - truth
            for k in ("trees", "cnn", "road")
        }
    for kind, folds in [("vision", 4), ("graph", 3)]:
        pred = np.full(len(rows), np.nan)
        for f in range(1, folds + 1):
            idx = [i for i, r in enumerate(rows) if r["fold"] == f]
            keys = [f"r3_{kind}-f{f}-s{s}" for s in (71, 72, 73)]
            for key in keys:
                p = read_prediction(root / (key + ".zip"), key, idx)
                np.testing.assert_allclose(
                    p[:, :, 3, 0].mean(1) * 100 - truth[idx], records[key]["errors"], atol=0.0001
                )
            pred[idx] = np.mean([records[k]["errors"] for k in keys], 0)
        err[kind] = pred
    out = []
    for folds, kinds in [(5, ["cnn", "road"]), (3, ["vision", "graph"]), (4, ["vision"])]:
        idx = [i for i, r in enumerate(rows) if r["fold"] <= folds]
        for k in kinds:
            out.append(
                dict(
                    model=k,
                    folds=folds,
                    **compare(err["trees"][idx], err[k][idx], [rows[i]["group"] for i in idx]),
                )
            )
    table(REPORT / "scale_blend.csv", out)


if __name__ == "__main__":
    main()
