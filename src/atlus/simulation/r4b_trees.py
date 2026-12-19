"""One three-head CPU CatBoost suite per fold."""

import json
import time
import numpy as np
from catboost import CatBoostRegressor
from .r4b_data import Panel, ROOT


def project(x):
    # Three ordered means. A pooled adjacent pair may require pooling all three.
    a, b, c, d = x.T
    ab, bc, abc = (a + b) / 2, (b + c) / 2, (a + b + c) / 3
    low = np.minimum(np.minimum(a, ab), abc)
    high = np.maximum(np.maximum(c, bc), abc)
    return np.clip(np.stack([low, a + b + c - low - high, high, d], 1), 0, 1)


def design(panel, ids, kind):
    x = panel.common[ids]
    y = panel.y[ids]
    w = panel.weight(ids)
    if kind == "global":
        offset = np.zeros_like(y)
        offset[:, :, :3] = x[:, :, :3]
        return x.reshape(len(ids) * 2, -1), (y - offset).reshape(-1, 4), np.repeat(w / 2, 2), offset
    if kind == "cell":
        c = panel.local[ids]
        features = np.concatenate([c, np.repeat(x[:, :, None], 16, axis=2)], 3)
        weights = np.broadcast_to(w[:, None, None] * panel.weights[ids, None, :] / 2, c.shape[:-1])
        return (
            features.reshape(len(ids) * 32, -1),
            (panel.cell[ids] - c[:, :, :, 0]).ravel(),
            weights.ravel(),
            c[:, :, :, 0],
        )
    a, b = x.transpose(1, 0, 2)

    def order(u, v):
        return np.c_[u, v, v - u, abs(v - u), panel.change[ids]]

    shift = b[:, 0] - a[:, 0]
    residual = panel.delta[ids] - shift
    gross = panel.gross[ids]
    return (
        np.vstack([order(a, b), order(b, a)]),
        np.vstack([np.c_[residual, gross], np.c_[-residual, gross]]),
        np.tile(w / 2, 2),
        shift,
    )


def decode(kind, raw, offset):
    if kind == "global":
        return project(raw + offset.reshape(-1, 4)).reshape(offset.shape)
    if kind == "cell":
        return (raw.reshape(offset.shape) + offset).clip(0, 1)
    a, b = np.split(raw, 2)
    delta = (offset + (a[:, 0] - b[:, 0]) / 2).clip(-1, 1)
    return np.c_[delta, np.clip((a[:, 1] + b[:, 1]) / 2, abs(delta), 1)]


def score(p, ids, kind, y):
    if kind == "global":
        err = abs(y - p.y[ids])[:, :, [0, 2]].mean((1, 2))
    elif kind == "cell":
        err = (abs(y - p.cell[ids]).mean(1) * p.weights[ids]).sum(1)
    else:
        err = abs(y[:, 0] - p.delta[ids])
    return p.average(ids, err)


def fit(p, fold, out, rounds=800):
    fit_ids, stop, test = p.split(fold)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    history, outputs = {}, {}
    for kind in ("global", "cell", "pair"):
        x, y, w, _ = design(p, fit_ids, kind)
        z, _, _, off = design(p, stop, kind)
        model = CatBoostRegressor(
            iterations=rounds,
            depth=5,
            learning_rate=0.04,
            l2_leaf_reg=5,
            random_seed=71,
            thread_count=5,
            loss_function="RMSE" if y.ndim == 1 else "MultiRMSE",
            allow_writing_files=False,
            verbose=False,
        )
        keep = w > 0
        model.fit(x[keep], y[keep], sample_weight=w[keep] / w[keep].mean())
        curve = [
            score(p, stop, kind, decode(kind, pred, off))
            for pred in model.staged_predict(z, eval_period=10, thread_count=5)
        ]
        chosen = int(np.argmin(curve) + 1) * 10
        model.shrink(chosen)
        model.save_model(str(out / (kind + ".cbm")))
        history[kind] = dict(rounds=chosen, stop=curve)
        print(fold, kind, chosen, round(time.monotonic() - start, 1), flush=True)
        if kind == "global":
            s = decode(kind, model.predict(z), off)
            diff = p.average(stop, abs(s[:, 1, 0] - s[:, 0, 0] - p.delta[stop]))
        if kind == "pair":
            direct = bool(min(curve) < diff)
            history.update(direct=direct, stop_difference=diff)
        a, _, _, offset = design(p, test, kind)
        outputs[kind] = decode(kind, model.predict(a), offset)
    y = outputs["global"]
    delta, gross = outputs["pair"].T
    selected = delta if direct else y[:, 1, 0] - y[:, 0, 0]
    np.savez(
        out / "predictions.npz",
        ids=test,
        y=y,
        cell=outputs["cell"],
        delta=selected,
        direct=delta,
        gross=gross,
    )
    history["seconds"] = time.monotonic() - start
    (out / "history.json").write_text(json.dumps(history))


if __name__ == "__main__":
    panel = Panel()
    for fold in range(1, 4):
        fit(panel, fold, ROOT / f"T{fold}")
