"""Two weighted CPU regressions per task. Commit history last."""

import json
import time
from pathlib import Path
import catboost
from catboost import CatBoostRegressor
import numpy as np
from .p7_data import Panel, ROOT, encode, decode, sha
from .r4p5_data import duration


def fit(panel, root, tier, fold, seed):
    task = f"B{'T' if tier == 'B' else 'W'}{fold}-{seed}"
    folder = root / task
    folder.mkdir(parents=True, exist_ok=True)
    history = folder / "history.json"
    sig = [panel.signature, task, catboost.__version__] + [
        sha(Path(__file__).with_name(n + ".py"))
        for n in ("p7_tree", "p7_data", "r4p6_data", "r4p5_data")
    ]
    if history.exists():
        prev = json.loads(history.read_bytes())
        if prev["signature"] != sig or any(sha(folder / k) != v for k, v in prev["files"].items()):
            raise ValueError("Invalid previous fit")
        return
    ids, stop, test = panel.split(fold)
    x = panel.x[tier]
    y = encode(panel.y, panel.b[tier])
    n = 1600 if fold else duration(root, "T", tier)

    def train(index, target, weights):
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
        return model.fit(x[index], target[index], sample_weight=weights * len(index))

    start = time.monotonic()
    model = train(ids, y, panel.weights(ids, True))
    curve = []
    if fold:
        for z in model.staged_predict(x[stop], eval_period=20, thread_count=4):
            curve.append(
                [
                    panel.score(stop, decode(z, panel.b[tier][stop], panel.profile[stop], project))
                    for project in (True, False)
                ]
            )
        n = (int(np.argmin(np.array(curve)[:, 0])) + 1) * 20
        model.shrink(n)
    primary = ids[panel.profile[ids]]
    risk = train(primary, panel.risk, panel.weights(primary))
    files = {}
    for name, m in [("tree.cbm", model), ("risk.cbm", risk)]:
        tmp = folder / "model.tmp"
        m.save_model(str(tmp))
        replay = CatBoostRegressor().load_model(str(tmp))
        np.testing.assert_allclose(m.predict(x[ids]), replay.predict(x[ids]))
        tmp.replace(folder / name)
        files[name] = sha(folder / name)
    if fold:
        path = folder / "predictions.npz"
        raw = model.predict(x[test])
        q = risk.predict(x[test])
        if not np.isfinite(np.c_[raw, q]).all():
            raise ValueError("Nonfinite output")
        np.savez(path, ids=test, raw=raw, risk=q)
        files[path.name] = sha(path)
    elapsed = time.monotonic() - start
    tmp = folder / "history.tmp"
    tmp.write_text(
        json.dumps(
            dict(best=n, stop=curve, seconds=elapsed, signature=sig, files=files, capped=n == 1600),
            allow_nan=False,
        )
    )
    tmp.replace(history)
    print(task, n, round(elapsed, 1), flush=True)


if __name__ == "__main__":
    p = Panel()
    for fold in (1, 2, 3):
        for tier in ("B", "W"):
            fit(p, ROOT / "fits", tier, fold, 71)
