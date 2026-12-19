"""CPU scorer replay on matched controls, including serialized weights."""

import json
import time
import torch
import numpy as np
from .phase6_score import Scorer, GPU, load
from .r4p6_data import ROOT, sha, Panel
from .r4p6_train import predict
from .phase6_evaluate import read


def drawing(extra):
    def grid(extra):
        links = []
        for x in range(-1000, 1001, 250):
            for y in range(-1000, 1001, 250):
                for u, v in ((x + 250, y), (x, y + 250)):
                    if max(u, v) > 1000 or (
                        x == 0 and u == 250 and y != 0 and not (extra and y == 500)
                    ):
                        continue
                    for a, b in [((x, y), (u, v)), ((u, v), (x, y))]:
                        links.append(dict(u=str(a), v=str(b), points=[a, b]))
        return dict(links=links)

    return grid(extra)


def verify(key, fold=0):
    torch.set_num_threads(2)
    scorer = Scorer(key, (71,) if fold else (71, 173), fold)
    a, b = drawing(False), drawing(True)

    def run(a, b, ref):
        output = scorer.score(dict(width_km=2.5, original=a, edited=b, control_reference=ref))
        if not output["supported"]:
            raise RuntimeError(output["reason"])
        return np.array(output["change"])

    np.testing.assert_allclose(run(a, a, "original"), 0, atol=1e-5)
    np.testing.assert_allclose(run(a, b, "original"), -run(b, a, "edited"), atol=1e-5)
    print(key, fold, "identity and reversal passed", flush=True)


def replay(p, k, f, s):
    key = "B" + k
    task = f"{key}{f}-{s}"
    path = (ROOT / "fits" if k == "T" else GPU) / task
    model, sig = load(path, "BN" if k == "D" else key)
    if sig != p.signature:
        raise ValueError("Panel signature")
    history = json.loads((path / "history.json").read_bytes())
    ids = p.split(f)[2] if f else np.arange(4)
    x = p.x["B"][ids]
    if k == "T":
        raw, risk = [m.predict(x) for m in model]
    else:
        subset = {}
        if k in "CG":
            for i in ids:
                with np.load(p.paths[i]) as z:
                    subset[i] = dict(z)
        else:
            subset = dict.fromkeys(ids)
        out = predict(model, torch.tensor(p.x["B"]), subset, ids, "cpu")
        raw, risk = out["raw"], out["risk"]
        np.testing.assert_allclose(raw[:4], history["replay"], atol=2e-4, rtol=2e-4)
    if f:
        reference = read(p, k, f)
        for name, v in [("raw", raw), ("risk", risk)]:
            np.testing.assert_allclose(v, reference[name], atol=2e-4, rtol=2e-4)
    print(task, "replayed", len(ids), flush=True)
    return dict(best=history["best"], receipt=sha(path / "history.json"))


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        verify(key[:2], int(key[2:]) if len(key) > 2 else 0)
