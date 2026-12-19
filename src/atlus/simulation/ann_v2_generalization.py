"""Post-hoc R1 checkpoint replay, comparing seen and excluded metros on identical maps."""

import argparse
import io
import json
import zipfile

import numpy as np
import torch

from .ann_v2_bundle import dump, open_bundle, sha
from .ann_v2_models import Predictor
from .ann_v2_train import SEEDS, static_inputs, experiment, predict_map
from .ann_v2_r2_reference import ROOT, REPORT, DATA
from .evaluate_v2 import group_means, bootstrap

EPOCHS = (25, 50, 100)


def load_models(kind, spec):
    models = {}
    for path in (ROOT / "r1" / "returned").rglob(kind + "-*.zip"):
        if sha(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("Unverified archive")
        with zipfile.ZipFile(path) as z:
            for file in z.namelist():
                if not file.endswith(("/epoch25.pt", "/epoch50.pt", "/resume.pt")):
                    continue
                state = torch.load(io.BytesIO(z.read(file)), map_location="cpu", weights_only=True)
                job = state["identity"]
                key = job["fold"], job["seed"], state["epoch"]
                if job != dict(spec, kind=kind, fold=key[0], seed=key[1]) or key in models:
                    raise ValueError("Unexpected checkpoint")
                sd = state["model"]
                net = Predictor(kind, {k[6:]: v for k, v in sd.items() if k.startswith("scale_")})
                net.load_state_dict(sd)
                models[key] = net.eval()
    if set(models) != {(f, s, e) for f in range(1, 6) for s in SEEDS for e in EPOCHS}:
        raise ValueError("Incomplete R1 checkpoint set")
    return models


def replay(kind):
    torch.set_num_threads(2)
    rows = open_bundle(DATA)
    spec = experiment(DATA, False, 100, 0.001)
    nets = load_models(kind, spec)
    cache = ROOT / "generalization" / kind / spec["manifest"]
    cache.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "r2" / "reference.npz") as a:
        frozen = a[kind]
    preds, labels = [], []
    for i, row in enumerate(rows):
        path = cache / (row["city"] + ".npy")
        if not path.exists():
            items = list(static_inputs(DATA / row["city"], kind))
            # For the in-sample comparison rotate the exclusion fold once.
            # Every map then appears once on each side and all weights stay fixed.
            data = np.stack(
                [
                    [
                        [predict_map(nets[f, s, e], items, "cpu").numpy() for s in SEEDS]
                        for e in EPOCHS
                    ]
                    for f in (row["fold"], row["fold"] % 5 + 1)
                ]
            )
            with path.with_suffix(".partial").open("wb") as f:
                np.save(f, data)
            path.with_suffix(".partial").replace(path)
        data = np.load(path)
        if data.shape != (2, 3, 3, 8, 4, 2) or not np.isfinite(data).all():
            raise ValueError("Malformed cache")
        np.testing.assert_allclose(data[0, 2], frozen[:, i], rtol=0, atol=2e-5)
        preds.append(data[..., 3, 0].astype(float).mean((2, 3)) * 100)
        with np.load(DATA / row["city"] / "y.npz") as y:
            labels.append(y["labels"][:, 3, :, 0, 0].mean() * 100)
        if (i + 1) % 10 == 0:
            print(kind, i + 1, flush=True)
    groups = np.array([r["group"] for r in rows])
    loss = group_means((np.stack(preds) - np.array(labels)[:, None, None]) ** 2, groups)
    out = dict(
        method=kind,
        maps=len(rows),
        groups=len(loss),
        epochs=EPOCHS,
        manifest=spec["manifest"],
        held_out_rmse=np.sqrt(loss[:, 0].mean(0)).tolist(),
        seen_rmse=np.sqrt(loss[:, 1].mean(0)).tolist(),
        held_out_gain_25_to_100=bootstrap(loss[:, 0, 0], loss[:, 0, 2]),
        seen_advantage_at_100=bootstrap(loss[:, 0, 2], loss[:, 1, 2]),
    )
    dump(REPORT / f"ann_v2_replay_{kind}.json", out)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["road", "cnn"])
    replay(parser.parse_args().kind)
