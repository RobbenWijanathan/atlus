"""Matched CPU baseline. Assessment predictions never select rounds."""

import json
import time
from catboost import CatBoostRegressor
import numpy as np
from .r4p5_data import Panel, ROOT, encode, stopping, duration, schedule, sha


def fit(panel, root, tier, fold, seed):
    folder = root / f"{tier}T{fold}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    history = folder / "history.json"
    if history.exists():
        prev = json.loads(history.read_bytes())
        if prev["signature"] != panel.signature or prev["model"] != sha(folder / "tree.cbm"):
            raise ValueError("Invalid previous fit")
        return
    ids, stop, test = panel.split(fold)
    x = panel.x[tier]
    y = encode(panel.y, panel.b[tier])
    weights = panel.weights(ids, True) * len(ids)
    n = 1600 if fold else duration(root, "T", tier)
    model = CatBoostRegressor(
        iterations=n,
        depth=5,
        learning_rate=0.04,
        l2_leaf_reg=5,
        random_seed=seed,
        thread_count=4,
        loss_function="MultiRMSE",
        boosting_type="Plain",
        allow_writing_files=False,
        verbose=False,
    )
    start = time.monotonic()
    model.fit(x[ids], y[ids], sample_weight=weights)
    curve = []
    if fold:
        curve = [
            stopping(panel, stop, z, tier)
            for z in model.staged_predict(x[stop], eval_period=20, thread_count=4)
        ]
        n = (int(np.argmin(curve)) + 1) * 20
        model.shrink(n)
        np.savez(folder / "predictions.npz", ids=test, raw=model.predict(x[test]))
    model.save_model(str(folder / "tree.cbm"))
    elapsed = time.monotonic() - start
    tmp = folder / "history.tmp"
    tmp.write_text(
        json.dumps(
            dict(
                best=n,
                stop=curve,
                seconds=elapsed,
                signature=panel.signature,
                model=sha(folder / "tree.cbm"),
                capped=n == 1600,
            )
        )
    )
    tmp.replace(history)
    print(folder.name, n, round(elapsed, 1), flush=True)


if __name__ == "__main__":
    p = Panel()
    for tier, _, fold, seed in schedule("T"):
        fit(p, ROOT / "fits", tier, fold, seed)
