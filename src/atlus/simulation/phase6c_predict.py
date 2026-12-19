"""Predict the fixed synthetic edit endpoints without loading bank results."""

import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .phase6c_manifest import OUT, verify, f, read, freeze, sha, graph, require, SIDES


def compile_one(task):
    from .phase6_score import compile_map

    group, side, x = task
    path = OUT / "maps" / f"{group}-{side}.npz"
    with zipfile.ZipFile(f.BUNDLE) as z:
        g, c = graph(z, x)
    data = compile_map(g, c, float(x["km"]))
    tmp = path.with_suffix(".new.npz")
    np.savez_compressed(tmp, **data)
    if path.exists():
        require(sha(path) == sha(tmp), "Map drift")
    tmp.replace(path)
    return group, side, sha(path)


def main():
    import torch
    from .phase6_score import Scorer, raw_prediction, decode

    verify()
    torch.set_num_threads(2)
    manifest = read(OUT / "manifest.json")
    jobs = [(k, s, r[s]) for k, r in manifest["groups"].items() for s in SIDES]
    (OUT / "maps").mkdir(exist_ok=True)
    freeze(
        OUT / "prediction_lock.json",
        {
            str(path): sha(path)
            for path in [
                OUT / "manifest.json",
                Path(__file__),
                Path(__file__).with_name("phase6c_manifest.py"),
            ]
        },
    )
    models = {k: Scorer(k) for k in ("BT", "BG")}
    results = {}
    start = time.time()
    with ProcessPoolExecutor(4) as pool:
        for i, (group, side, digest) in enumerate(pool.map(compile_one, jobs), 1):
            path = OUT / "maps" / f"{group}-{side}.npz"
            require(sha(path) == digest, "Invalid cached input")
            with np.load(path) as z:
                a = dict(z)
            x = a["common"][None]
            b = x[:, [0, 2]]
            pred = dict(static=[float(100 * b[0, 0])] * 2, map=digest)
            for k, scorer in models.items():
                members = np.stack([raw_prediction(m, k, x, a) for m in scorer.models])
                pred[k] = (100 * decode(members.mean(0)[:, :4], b, np.ones(1))[0, :, 0]).tolist()
            results.setdefault(group, {})[side] = pred
            if i % 10 == 0:
                print(i, round(time.time() - start), flush=True)
    require(len(results) == 76, "Incomplete predictions")
    freeze(OUT / "predictions.json", results)
    freeze(
        OUT / "predictions.sha256.json",
        {str(p): sha(p) for p in [OUT / "predictions.json", OUT / "prediction_lock.json"]},
    )
    print("Locked", sha(OUT / "predictions.json"), flush=True)


if __name__ == "__main__":
    main()
