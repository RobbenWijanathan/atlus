"""Isolated R2 training jobs. Reuse R1 features, group weights and evaluation units."""

import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .ann_v2_bundle import open_bundle, dump, sha, expected, POLICIES
from .ann_v2_fast import BatchCache, loss_sum
from .ann_v2_models import statistics
from .ann_v2_train import Dataset, partition, checkpoint, PROGRAM, SEEDS
from .ann_v2_r2_model import CELLS, RoadModel, predict_map

MODULES = PROGRAM + ("ann_v2_r2_model", "ann_v2_r2_train", "ann_v2_r2_evaluate")
MANIFEST = "e55469cbedfed2d0fb795586fba4d2c0a1c9410b7256aed34e4ebc5835df1738"
DESIGN = "ef4d6455e6255d1b46ef65e61a2d1963362f868a72c3f2fd9594612e0d5d6388"


def jobs():
    # Rotate the first cell within consecutive matched fold/seed triples.
    cells = CELLS[1:]
    for fold in range(1, 6):
        for j, seed in enumerate(SEEDS):
            i = (fold - 1 + j) % 3
            for cell in cells[i:] + cells[:i]:
                yield cell, fold, seed


def key(cell, fold, seed):
    return f"r2_{cell}-f{fold}-s{seed}"


def experiment(data, assets, smoke=False):
    ref = json.loads((assets / "reference.json").read_bytes())
    design = assets / "ann_v2_r2_design.json"
    if sha(design) != DESIGN:
        raise ValueError("Changed R2 design")
    if (
        sha(data / "manifest.json") != MANIFEST
        or ref["manifest"] != MANIFEST
        or sha(design) != ref["design"]
        or sha(assets / "reference.npz") != ref["reference"]
        or ref["model"] != sha(Path(__file__).with_name("ann_v2_r2_model.py"))
        or set(ref["max_abs"]) != {f"road-f{f}-s{s}" for f in range(1, 6) for s in SEEDS}
        or not all(0 <= v <= 2e-5 for v in ref["max_abs"].values())
    ):
        raise ValueError("R2 needs matched data and verified baseline")
    return dict(
        revision="inbound-r2",
        manifest=MANIFEST,
        design=ref["design"],
        reference=ref["reference"],
        exposure=sha(assets / "exposure.json"),
        smoke=smoke,
        epochs=1 if smoke else 100,
        code={k: sha(Path(__file__).with_name(k + ".py")) for k in MODULES},
    )


class RoadData(Dataset):
    def __init__(self, data, rows):
        super().__init__(data, rows, need="road")
        for r, items in zip(rows, self.data):
            with np.load(data / r["city"] / "y.npz") as z:
                h = z["halted"]
            if (
                h.shape != (8, 4, 2, 2, len(items[0]["road"]))
                or not np.array_equal(np.isfinite(h).any(-1), expected(r["panel"]))
                or np.any((h < 0) | (h > 1))
            ):
                raise ValueError("Invalid or missing road targets")
            self.halts.append(h.astype("f", copy=False))


class RoadCache(BatchCache):
    def __init__(self, ds, device):
        super().__init__(ds, "road", device, limit_mib=1536)
        self.active = None

    def training_fold(self, indices):
        self.active = frozenset(indices)
        self.cached.clear()
        self.used = 0

    def batch(self, i, auxiliary):
        if self.active is None or i not in self.active:
            raise ValueError("Requested held-out training labels")
        ((_, graph, y, _),) = self.get(i)
        h = torch.as_tensor(self.ds.halts[i], device=self.device) if auxiliary else None
        return graph, y, h


def blocks(model, graph):
    # Never copy a large map four times. Keep optimizer boundaries independent of tiling.
    if model.cell[0] == "0":
        return 4
    size = len(graph["road"]) + len(graph["turn"]) + len(graph["conflicts"])
    return 4 if size <= 60000 else 2 if size <= 120000 else 1


def backward(model, graph, y, h, scale, step=None):
    if hasattr(model, "halt") != (h is not None):
        raise ValueError("Supervision mismatch")
    step = step or blocks(model, graph)
    if step not in (1, 2, 4):
        raise ValueError("Invalid load block")
    total = y.new_zeros(())
    for start in range(0, 4, step):
        end = start + step
        target = None if h is None else h[:, start:end]
        loss = loss_sum(model(graph, start, end), y[:, start:end], target) * (step / 4 / scale)
        loss.backward()
        total += loss.detach()
    return total


def epoch(model, opt, cache, groups, order):
    model.train()
    names = sorted(groups)
    for pos in range(0, len(order), 8):
        chunk = order[pos : pos + 8]
        opt.zero_grad(set_to_none=True)
        for idx in chunk:
            members = groups[names[idx]]
            for i in members:
                batch = cache.batch(i, hasattr(model, "halt"))
                backward(model, *batch, len(chunk) * len(members) * len(POLICIES))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()


def restore(path, device="cpu", identity=None):
    state = torch.load(path, weights_only=True, map_location="cpu")
    job = state["identity"]
    if (identity is not None and job != identity) or state["epoch"] != job["epochs"]:
        raise ValueError("Checkpoint identity or epoch mismatch")
    stats = {k[6:]: v for k, v in state["model"].items() if k.startswith("scale_")}
    model = RoadModel(job["kind"].removeprefix("r2_"), stats)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def verified(folder, job):
    meta = json.loads((folder / "fit.json").read_bytes())
    if (
        meta["identity"] != job
        or meta["predictions"] != sha(folder / "oof.npz")
        or meta["checkpoint"] != sha(folder / "resume.pt")
    ):
        raise ValueError("Changed or incompatible R2 fit")
    return meta


def fit(ds, cache, out, spec, cell, fold, seed, on_checkpoint=None):
    if (cell, fold, seed) not in jobs():
        raise ValueError("Unplanned R2 fit")
    job = dict(spec, kind="r2_" + cell, fold=fold, seed=seed)
    device = cache.device
    if not spec["smoke"] and (device != "cuda" or spec["epochs"] != 100 or len(ds.rows) != 102):
        raise ValueError("Formal R2 training requires CUDA and all development maps")
    folder = out / key(cell, fold, seed)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "fit.json").exists():
        verified(folder, job)
        return folder
    groups, test = partition(ds.rows, fold)
    train = [i for indices in groups.values() for i in indices]
    cache.training_fold(train)
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RoadModel(cell, statistics(x for i in train for x in ds.data[i])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    last = folder / "resume.pt"
    start, seconds = 0, 0.0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["identity"] != job or not 0 < state["epoch"] <= spec["epochs"]:
            raise ValueError("Foreign checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        start, seconds = state["epoch"], state["seconds"]
    began = time.monotonic()
    for j in range(start + 1, spec["epochs"] + 1):
        epoch(model, opt, cache, groups, rng.permutation(len(groups)))
        if j % 5 == 0 or j == spec["epochs"]:
            state = dict(
                identity=job,
                epoch=j,
                model=model.state_dict(),
                opt=opt.state_dict(),
                rng=rng.bit_generator.state,
                seconds=seconds + time.monotonic() - began,
            )
            checkpoint(last, state)
            if on_checkpoint is not None:
                on_checkpoint(last, j)
            if j in (25, 50):
                checkpoint(folder / f"epoch{j}.pt", state)
            print(folder.name, j, flush=True)
    arrays = dict(indices=np.asarray(test))
    preds = []
    for i in test:
        pred, h = predict_map(model, ds.data[i], auxiliary=True)
        preds.append(pred.cpu().numpy())
        if h is not None:
            arrays[f"h{i}"] = h.cpu().numpy()
    arrays["pred"] = np.stack(preds)
    for a in [v for k, v in arrays.items() if k != "indices"]:
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError("Nonfinite or out-of-range prediction")
    clone = restore(last, device, job)
    np.testing.assert_allclose(
        predict_map(clone, ds.data[test[0]])[0].cpu().numpy(), preds[0], atol=2e-5, rtol=0
    )
    with (folder / "oof.partial").open("wb") as f:
        np.savez_compressed(f, **arrays)
    (folder / "oof.partial").replace(folder / "oof.npz")
    dump(
        folder / "fit.json",
        dict(
            identity=job,
            predictions=sha(folder / "oof.npz"),
            checkpoint=sha(last),
            seconds=state["seconds"],
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name() if device == "cuda" else device,
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )
    return folder


def setup(data, assets, out, smoke=False):
    torch.set_num_threads(1)
    spec = experiment(data, assets, smoke)
    rows = open_bundle(data)
    device = "cpu" if smoke else "cuda"
    if smoke:
        # One real development drawing per fold, independent of label values.
        rows = [
            min(
                (r for r in rows if r["fold"] == f),
                key=lambda r: (data / r["city"] / "x.npz").stat().st_size,
            )
            for f in range(1, 6)
        ]
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out = out / ("integration" if smoke else "development")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "experiment.json"
    if path.exists() and json.loads(path.read_bytes()) != spec:
        raise ValueError("Changed run, use a new output directory")
    dump(path, spec)
    ds = RoadData(data, rows)
    return ds, RoadCache(ds, device), out, spec
