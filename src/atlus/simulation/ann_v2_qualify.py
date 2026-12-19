"""R1 GPU preflight. Never use assessment maps for benchmarking or restart checks."""

import gc
from pathlib import Path
import time
from tempfile import TemporaryDirectory
import numpy as np
import torch
from .ann_v2_compare import LIMITS, check
from .ann_v2_fast import BatchCache, combine, move, forward
from .ann_v2_models import PRIMARY_NETS, Predictor, statistics, tensors
from .ann_v2_bundle import dump, open_bundle
from .ann_v2_train import Dataset, partition, train, device_for, experiment


def inference(model, items, device):
    """Cross execution mode with batching, preserving policy order without any targets."""
    kind = model.kind
    model.eval()
    blocks = BatchCache(None, kind, device).blocks(items)

    def measure(batched, inference_mode):
        out = [None] * len(items)
        with torch.inference_mode() if inference_mode else torch.no_grad():
            if batched:
                for ids in blocks:
                    batch = move(combine([items[i] for i in ids], kind), device)
                    y = forward(model, batch)[0]
                    for i, v in zip(ids, y):
                        out[i] = v
            else:
                out = [model(tensors(x, device, kind))[0] for x in items]
            return torch.stack(out)

    reference = measure(False, False)
    options = [(a, b) for a in (False, True) for b in (False, True)]
    times = {f"batch{int(a)}_infer{int(b)}": [] for a, b in options}
    for trial in range(7):
        for a, b in options if trial % 2 else options[::-1]:
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            pred = measure(a, b)
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            torch.testing.assert_close(pred, reference, rtol=0, atol=LIMITS["prediction"])
            if trial:
                times[f"batch{int(a)}_infer{int(b)}"].append(seconds)
    return times


def qualify(data, out):
    device = device_for(False)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    rows = open_bundle(data)
    groups, _ = partition(rows, 1)
    indices = [i for members in groups.values() for i in members]
    result = dict(
        experiment=experiment(data, False, 100, 0.001),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        fold=1,
        train_maps=len(indices),
        train_groups=len(groups),
        limits=LIMITS,
        models={},
        passed=False,
    )
    out.mkdir(parents=True, exist_ok=True)
    report = out / "qualification.json"
    dump(report, result)
    for kind in PRIMARY_NETS:
        gc.collect()
        torch.cuda.empty_cache()
        ds = Dataset(data, rows, need=kind)
        order = sorted(indices, key=lambda i: len(ds.data[i][0]["road"]))
        chosen = [order[len(order) // 2], order[-1]]
        if kind == "route":
            chosen.append(max(indices, key=lambda i: sum(len(x["paths"]) for x in ds.data[i])))
        torch.manual_seed(71)
        stats = statistics(x for i in indices for x in ds.data[i])
        model = Predictor(kind, stats).to(device)
        cache = BatchCache(ds, kind, device)
        samples = []
        for i in dict.fromkeys(chosen):
            errors = check(ds, i, model, cache, device)
            samples.append(dict(city=rows[i]["city"], errors=errors))
            result["models"][kind] = dict(samples=samples)
            dump(report, result)
            if not all(errors[k] <= v for k, v in LIMITS.items()):
                raise ValueError(f"{kind} failed numerical qualification: {errors}")
            samples[-1]["inference_seconds"] = inference(model, ds.data[i], device)
        # Exercise a complete training fold, then rebuild the trainer from the saved
        # weights, optimizer and permutation state. Predict only on training fixtures.
        with TemporaryDirectory(dir=out) as folder:
            job = dict(seed=71, kind=kind, fold=1, lr=0.001, preflight=True)
            for stop in (1, 2):
                _, log = train(ds, groups, chosen[:1], job, Path(folder), device, stop, cache)
                saved = torch.load(
                    Path(folder) / "resume.pt", map_location="cpu", weights_only=True
                )
                steps = {int(v["step"]) for v in saved["opt"]["state"].values()}
                if saved["epoch"] != stop or steps != {stop * ((len(groups) + 7) // 8)}:
                    raise ValueError("Optimizer restart failed")
                result["models"][kind][f"epoch{stop}"] = log
        dump(report, result)
        model = ds = cache = None
    result["passed"] = True
    dump(report, result)
    return result
