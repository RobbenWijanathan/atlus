"""Refit the registered tree reference on every development base, without a validation read."""

import json
from pathlib import Path
import numpy as np
from catboost import CatBoostRegressor
from .r4b_data import Panel, digest, ROOT
from .r4b_trees import design


def main():
    panel = Panel()
    ids = np.arange(len(panel.pairs))
    histories = [
        json.loads((ROOT / f"T{fold}" / "history.json").read_bytes()) for fold in range(1, 4)
    ]
    out = Path("dataset/outputs/r4d/full-tree")
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        manifest=digest(ROOT / "manifest.json"),
        bases=len(set(panel.base)),
        pairs=len(ids),
        direct=sum(h["direct"] for h in histories) >= 2,
        models={},
    )
    for kind in ("global", "cell", "pair"):
        x, y, w, _ = design(panel, ids, kind)
        rounds = int(np.median([h[kind]["rounds"] for h in histories]))
        keep = w > 0
        model = CatBoostRegressor(
            iterations=rounds,
            depth=5,
            learning_rate=0.04,
            l2_leaf_reg=5,
            random_seed=71,
            thread_count=3,
            loss_function="RMSE" if y.ndim == 1 else "MultiRMSE",
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x[keep], y[keep], sample_weight=w[keep] / w[keep].mean())
        path = out / (kind + ".cbm")
        temp = path.with_suffix(".tmp")
        model.save_model(str(temp))
        clone = CatBoostRegressor()
        clone.load_model(str(temp))
        np.testing.assert_allclose(model.predict(x[:16]), clone.predict(x[:16]), rtol=0, atol=1e-12)
        temp.replace(path)
        metadata["models"][kind] = dict(rounds=rounds, sha256=digest(path), rows=int(keep.sum()))
        print(kind, metadata["models"][kind], flush=True)
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
