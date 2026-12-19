"""Frozen two-seed model replay. Development layouts only, no reserve readers."""

import json
from pathlib import Path

import numpy as np

from .phase5_evaluate import ROOT, Panel, decode, sha
from .phase5_score import Scorer, raw_prediction

MODELS = tuple(a + b for a in "AB" for b in "TNCG")


def check_inputs(p):
    for path, digest in json.loads((ROOT / "lock.json").read_bytes()).items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Lock mismatch {path}")
    coverage = json.loads((ROOT / "coverage.json").read_bytes())
    cities = set(p.group[p.real])
    for role in ("calibration", "confirmation"):
        reserved = set(coverage[role]["cities"])
        if cities & reserved:
            raise ValueError("Reserved city in development")
        cities |= reserved
    for fold in range(4):
        fit, stop, _ = p.split(fold)
        if p.real[fit].any() or p.real[stop].any():
            raise ValueError("Real training data")
    if len(set(p.group[p.real])) != 20 or p.real.sum() != 23:
        raise ValueError("Changed real panel")


def replay():
    import torch

    torch.set_num_threads(3)
    p = Panel()
    check_inputs(p)
    ids = np.flatnonzero(p.real)
    results = dict(ids=ids, signature=p.signature)
    maps = []
    for i in ids:
        with np.load(p.paths[i]) as archive:
            maps.append(dict(archive))
    for key in MODELS:
        scorer = Scorer(key)
        for folder in scorer.folders:
            sig = json.loads((folder / "history.json").read_bytes())["signature"]
            if (sig if key[1] == "T" else sig[0]) != p.signature:
                raise ValueError("Wrong refit panel")
        x = p.x[key[0]][ids].astype("f")
        raw = np.array(
            [
                np.concatenate(
                    [
                        raw_prediction(model, key, row[None], a)
                        for row, a in zip(x, maps, strict=True)
                    ]
                )
                for model in scorer.models
            ]
        )
        if raw.shape != (2, len(ids), 4) or not np.isfinite(raw).all():
            raise ValueError("Incomplete refit")
        results[key] = raw
        print(key, raw.shape, flush=True)
    target = ROOT / "transfer_raw.npz"
    np.savez(target, **results)
    print(sha(target))


if __name__ == "__main__":
    replay()
