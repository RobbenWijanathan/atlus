"""Verify frozen R1 results and replay all road fits before reusing cell 00."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import torch

from .ann_v2_bundle import dump, open_bundle, sha
from .ann_v2_r1_cli import recovery
from .ann_v2_train import experiment, static_inputs, SEEDS
from .ann_v2_r2_model import RoadModel, predict_map
from .evaluate_v2 import predictions, metrics

DATA = Path("dataset/outputs/simulation/catalog/ann_inbound_r1")
ROOT = Path("dataset/outputs/colab-v2")
REPORT = Path("dataset/reports/mobility_data_pilot")


def run():
    torch.set_num_threads(1)
    r1, dest = ROOT / "r1", ROOT / "r2"
    dest.mkdir(exist_ok=True)
    design = json.loads((REPORT / "ann_v2_r2_design.json").read_bytes())
    scores = REPORT / "ann_v2_results_r1.json"
    if (
        sha(scores) != design["r1_results_sha256"]
        or sha(DATA / "manifest.json") != design["manifest_sha256"]
    ):
        raise ValueError("Different reference or data")
    rows = open_bundle(DATA)
    jobs = json.loads((r1 / "transfer/jobs.json").read_bytes())
    diffs, results = {}, {}
    with TemporaryDirectory(dir=dest) as name:
        tmp = Path(name)
        done, spec = recovery(r1 / "returned", jobs, tmp / "prior.zip")
        if len(done) != len(jobs) or spec != experiment(DATA, False, 100, 0.001):
            raise ValueError("Incomplete or foreign reference")
        with zipfile.ZipFile(tmp / "prior.zip") as z:
            z.extractall(tmp)
        y = np.stack([np.load(DATA / r["city"] / "y.npz")["labels"] for r in rows])
        groups = np.array([r["group"] for r in rows])
        for kind in ("road", "trees", "cnn", "mean"):
            seeds = [0] if kind in ("trees", "mean") else SEEDS
            v = np.stack([predictions(tmp, spec, rows, kind, s) for s in seeds])
            score = metrics(y, v.mean(0), groups)[0]
            original = json.loads(scores.read_bytes())["results"][kind]
            for k in ("high_rmse", "low_mae", "inbound_mae", "brier"):
                np.testing.assert_allclose(score[k], original[k], atol=1e-7)
            results[kind] = v
        for fold in range(1, 6):
            nets = {}
            for seed in SEEDS:
                key = f"road-f{fold}-s{seed}"
                archives = list((r1 / "returned").rglob(f"road-{fold}-s{seed}.zip"))
                if not archives:
                    archives = list((r1 / "returned").rglob(f"road-{fold}.zip"))
                (archive,) = archives
                with zipfile.ZipFile(archive) as z:
                    state = torch.load(
                        io.BytesIO(z.read(key + "/resume.pt")),
                        weights_only=True,
                        map_location="cpu",
                    )
                if (
                    state["identity"] != dict(spec, kind="road", fold=fold, seed=seed)
                    or state["epoch"] != 100
                ):
                    raise ValueError("Wrong baseline checkpoint")
                stats = {k[6:]: v for k, v in state["model"].items() if k.startswith("scale_")}
                net = RoadModel("00", stats)
                net.load_state_dict(state["model"])
                nets[key] = net
                diffs[key] = 0.0
            for i, r in enumerate(rows):
                if r["fold"] != fold:
                    continue
                items = list(static_inputs(DATA / r["city"], "road"))
                for j, (key, net) in enumerate(nets.items()):
                    observed = predict_map(net, items)[0].numpy()
                    delta = float(np.abs(observed - results["road"][j, i]).max())
                    if not np.isfinite(delta) or delta > 2e-5:
                        raise ValueError((key, r["city"], delta))
                    diffs[key] = max(diffs[key], delta)
            print("Verified fold", fold, max(diffs.values()), flush=True)
    output = dest / "reference.npz"
    np.savez_compressed(output, **results)
    dump(
        dest / "reference.json",
        dict(
            manifest=spec["manifest"],
            reference=sha(output),
            design=sha(REPORT / "ann_v2_r2_design.json"),
            model=sha(Path(__file__).with_name("ann_v2_r2_model.py")),
            max_abs=diffs,
            maps=len(rows),
            predictions=len(rows) * 3 * 8 * 4 * 2,
        ),
    )


if __name__ == "__main__":
    run()
