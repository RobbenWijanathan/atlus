"""Fold-isolated V2 training. Formal runs require the complete frozen bundle and CUDA."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import platform
import random
import numpy as np
import torch

from .ann_v2_bundle import open_bundle, features, average, dump, sha, LOADS, POLICIES
from .ann_v2_fast import BatchCache, epoch as train_epoch, share_inputs
from .ann_v2_models import (
    BASELINES,
    PRIMARY,
    PRIMARY_NETS,
    Predictor,
    prepare,
    tensors,
    statistics,
    objective,
)
from .ann_v2_raster import geometry, sparse, VERSION as RASTER_VERSION

PROGRAM = (
    "ann_v2_bundle",
    "ann_v2_models",
    "ann_v2_fast",
    "ann_v2_raster",
    "ann_v2_train",
    "evaluate_v2",
)

SEEDS = (71, 72, 73)
EPOCHS = (25, 50, 100)


def device_for(smoke):
    if not smoke and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for formal Colab runs")
    return "cpu" if smoke else "cuda"


class Dataset:
    def __init__(self, path, rows, geometry=False, need="route"):
        self.rows, self.data, self.labels, self.halts = rows, [], [], []
        for row in rows:
            folder = path / row["city"]
            with np.load(folder / "y.npz") as f:
                self.labels.append(average(f["labels"]).astype("f"))
                if need == "aux":
                    self.halts.append(f["halted"])
            maps = []
            for item in static_inputs(folder, need, geometry):
                for k in ("shape_ptr", "centerline", "turns", "turn_ptr"):
                    item.pop(k)
                if need not in ("route", "aux", "shuffled"):
                    for k in ("paths", "path_ptr"):
                        item.pop(k)
                maps.append(item)
            share_inputs(maps)
            self.data.append(maps)
        self.labels = np.stack(self.labels)

    def examples(self, i, kind):
        if kind == "aggregate":
            yield (
                dict(summary=np.mean([x["summary"] for x in self.data[i]], axis=0)),
                self.labels[i].mean(0),
                None,
            )
        else:
            for j, x in enumerate(self.data[i]):
                yield x, self.labels[i, j], self.halts[i][j] if kind == "aux" else None


def static_inputs(folder, kind, without_probes=False):
    """Feature-only path shared with serving. Centerlines and ends are shared across policies."""
    geom = None
    for x in features(folder):
        raster = None
        if kind == "cnn":
            if geom is None:
                geom = geometry(x)
            raster = sparse(x, geom)
        yield prepare(x, without_probes, raster=raster)


def partition(rows, fold):
    train = defaultdict(list)
    test = []
    for i, r in enumerate(rows):
        if r["fold"] == fold:
            test.append(i)
        else:
            train[r["group"]].append(i)
    if not train or not test or set(train) & {rows[i]["group"] for i in test}:
        raise ValueError("Missing fold or group leakage")
    return dict(train), test


def simple(ds, groups, test, kind):
    from sklearn.ensemble import GradientBoostingRegressor

    indices = [i for members in groups.values() for i in members]
    w = np.repeat([1 / len(groups[ds.rows[i]["group"]]) for i in indices], 8)
    x = np.stack([x["summary"] for i in indices for x in ds.data[i]]).astype(float)
    xt = np.stack([x["summary"] for i in test for x in ds.data[i]]).astype(float)
    y = ds.labels[indices].reshape(-1, 8)
    if kind == "directness":
        # Context reachability, followed by mean directness across the probe bank.
        x, xt = x[:, [8, 114]], xt[:, [8, 114]]
    mean = np.average(x, weights=w, axis=0)
    scale = np.sqrt(np.average((x - mean) ** 2, weights=w, axis=0))
    scale[scale < 1e-5] = 1.0
    x, xt = (x - mean) / scale, (xt - mean) / scale
    center = np.average(y, weights=w, axis=0)
    if kind == "mean":
        result = np.tile(center, (len(xt), 1))
    elif kind == "trees":
        result = np.column_stack(
            [
                GradientBoostingRegressor(
                    n_estimators=60,
                    max_depth=2,
                    learning_rate=0.05,
                    min_samples_leaf=4,
                    random_state=41,
                )
                .fit(x, col, sample_weight=w)
                .predict(xt)
                for col in y.T
            ]
        )
    elif kind in ("ridge", "directness"):
        beta = np.linalg.solve((x.T * w) @ x + 10 * np.eye(x.shape[1]), (x.T * w) @ (y - center))
        result = center + xt @ beta
    else:
        raise ValueError(kind)
    return np.clip(result, 0, 1).reshape(len(test), 8, 4, 2)


def checkpoint(path, state):
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Predictor(
        state["identity"]["kind"],
        {k.removeprefix("scale_"): v for k, v in state["model"].items() if k.startswith("scale_")},
    )
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.inference_mode()
def predict_map(model, items, device):
    """One policy profile per drawing. Does not access training labels."""
    model.eval()
    if model.kind == "dense":
        from .ann_v2_fast import combine, forward, move

        return forward(model, move(combine(items, "dense"), device))[0]
    return torch.stack([model(tensors(x, device, model.kind))[0] for x in items])


def predict(model, ds, test, kind, device):
    out = (
        torch.stack(
            [predict_map(model, [x for x, _, _ in ds.examples(i, kind)], device) for i in test]
        )
        .cpu()
        .numpy()
    )
    if kind == "aggregate":
        out = np.repeat(out, 8, axis=1)
    return out


def train(ds, groups, test, job, folder, device, epochs, cache=None):
    kind, seed = job["kind"], job["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stats = statistics(x for members in groups.values() for i in members for x in ds.data[i])
    model = Predictor(kind, stats).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"], weight_decay=0.001)
    last = folder / "resume.pt"
    start, elapsed = 0, 0.0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["identity"] != job:
            raise ValueError("Checkpoint belongs to a different fit")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = state["epoch"], state["seconds"]
        rng.bit_generator.state = state["rng"]
    nparams = sum(p.numel() for p in model.parameters())
    began = time.perf_counter()
    group_ids = sorted(groups)
    for epoch in range(start + 1, epochs + 1):
        model.train()
        order = rng.permutation(len(group_ids))
        train_epoch(model, opt, ds, groups, device, kind, order, cache)
        if epoch in EPOCHS or epoch == epochs or epoch % 5 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            state = dict(
                identity=job,
                model=model.state_dict(),
                opt=opt.state_dict(),
                epoch=epoch,
                rng=rng.bit_generator.state,
                seconds=elapsed + time.perf_counter() - began,
            )
            if epoch in EPOCHS or epoch == epochs:
                checkpoint(folder / f"epoch{epoch}.pt", state)
            checkpoint(last, state)
            print(kind, job["fold"], seed, epoch, round(state["seconds"], 2), "seconds", flush=True)
    result = predict(model, ds, test, kind, device)
    # Check a fresh instance against the in-memory predictions before publishing.
    check = restore(last, device)
    repeat = predict(check, ds, test[:1], kind, device)
    np.testing.assert_allclose(result[:1], repeat, rtol=1e-4, atol=1e-5)
    return result, dict(
        seconds=elapsed + time.perf_counter() - began,
        parameters=nparams,
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        checkpoint=sha(last),
    )


def benchmark(ds, kind, device, indices):
    """Profile complete drawings with every probe retained, without using assessment folds."""
    order = sorted(indices, key=lambda i: len(ds.data[i][0]["road"]))
    stats = statistics(x for i in order for x in ds.data[i])
    model = Predictor(kind, stats).to(device)
    logs = []
    for i in (order[len(order) // 2], order[-1]):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model.zero_grad(set_to_none=True)
        x, y, h = next(ds.examples(i, kind))
        loss = objective(
            model(tensors(x, device, kind)),
            torch.as_tensor(y, device=device),
            torch.as_tensor(h, device=device) if h is not None else None,
        )
        loss.backward()
        if device == "cuda":
            torch.cuda.synchronize()
        logs.append(
            dict(
                city=ds.rows[i]["city"],
                roads=len(ds.data[i][0]["road"]),
                seconds=time.perf_counter() - start,
                loss=float(loss.detach().cpu()),
                peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
            )
        )
    return logs


def experiment(data, smoke, epochs, lr):
    code = {k: sha(Path(__file__).with_name(k + ".py")) for k in PROGRAM}
    return dict(
        manifest=sha(data / "manifest.json"),
        code=code,
        smoke=smoke,
        epochs=epochs,
        lr=lr,
        revision="inbound-r1",
        candidates=list(PRIMARY),
        raster=RASTER_VERSION,
        splits=5,
        seeds=[71] if smoke else list(SEEDS),
    )


def execute(data, out, kinds, folds, seeds, smoke=False, epochs=100, lr=0.001, profile=False):
    torch.set_num_threads(1)
    device = device_for(smoke)
    if (not smoke and (epochs != 100 or lr != 0.001 or not set(seeds) <= set(SEEDS))) or not set(
        folds
    ) <= set(range(1, 6)):
        raise ValueError("Different comparison setting")
    rows = open_bundle(data, smoke=smoke)
    root = out / ("integration" if smoke else "development")
    root.mkdir(parents=True, exist_ok=True)
    if any(not v or len(set(v)) != len(v) for v in (kinds, folds, seeds)) or not set(kinds) <= set(
        PRIMARY
    ):
        raise ValueError("Invalid R1 shard")
    spec = experiment(data, smoke, epochs, lr)
    if (root / "experiment.json").exists() and json.loads(
        (root / "experiment.json").read_bytes()
    ) != spec:
        raise ValueError("Changed run. Use a new result directory.")
    dump(root / "experiment.json", spec)
    environment = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        numpy=np.__version__,
    )
    for kind in kinds:
        ds = Dataset(data, rows, need=kind)
        cache = BatchCache(ds, kind, device) if kind in PRIMARY_NETS else None
        for fold in folds:
            groups, test = partition(rows, fold)
            if profile:
                if kind in PRIMARY_NETS:
                    log = benchmark(ds, kind, device, [i for g in groups.values() for i in g])
                    dump(
                        root / f"profile-{kind}-{fold}.json",
                        dict(environment=environment, rows=log),
                    )
                    print(log, flush=True)
                continue
            for seed in seeds if kind in PRIMARY_NETS else [0]:
                job = dict(**spec, kind=kind, fold=fold, seed=seed)
                folder = root / f"{kind}-f{fold}-s{seed}"
                folder.mkdir(exist_ok=True)
                record = folder / "fit.json"
                if record.exists():
                    prior = json.loads(record.read_bytes())
                    if (
                        prior["identity"] != job
                        or prior["predictions"] != sha(folder / "oof.npz")
                        or (
                            kind in PRIMARY_NETS
                            and prior["checkpoint"] != sha(folder / "resume.pt")
                        )
                    ):
                        raise ValueError("Changed fit")
                    continue
                begin = time.perf_counter()
                if kind in BASELINES:
                    pred = simple(ds, groups, test, kind)
                    log = dict(seconds=time.perf_counter() - begin)
                else:
                    pred, log = train(ds, groups, test, job, folder, device, epochs, cache)
                if pred.shape != (len(test), 8, 4, 2) or not np.isfinite(pred).all():
                    raise ValueError("Invalid predictions")
                np.savez(folder / "oof.npz", indices=test, pred=pred)
                dump(
                    record,
                    dict(
                        identity=job,
                        environment=environment,
                        predictions=sha(folder / "oof.npz"),
                        **log,
                    ),
                )
        del cache, ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=PRIMARY)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(1, 6)))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--profile", action="store_true")
    a = parser.parse_args()
    execute(
        a.data,
        a.out,
        a.models,
        a.folds,
        [71] if a.smoke else a.seeds,
        a.smoke,
        1 if a.smoke else 100,
        profile=a.profile,
    )
