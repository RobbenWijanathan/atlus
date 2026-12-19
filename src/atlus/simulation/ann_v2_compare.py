"""Matched equivalence and throughput measurements. No assessment or saved fits."""

from copy import deepcopy
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from .ann_v2_bundle import open_bundle, sha
from .ann_v2_models import NETS, Predictor, objective, statistics, tensors
from .ann_v2_fast import BatchCache, epoch, forward, loss_sum
from .ann_v2_train import Dataset, partition, device_for

LIMITS = dict(prediction=2e-5, auxiliary=2e-5, loss=2e-6, grad_rel=2e-4, update_rel=2e-3)


def emit(tag, **fields):
    print(
        "V2BENCH " + json.dumps(dict(tag=tag, **fields), allow_nan=False, separators=(",", ":")),
        flush=True,
    )


def relative(a, b):
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a).clamp_min(1e-9))


def check(ds, index, base, cache, device):
    """Same starting weights and all policies of one drawing, one AdamW update."""
    kind = base.kind
    width = 1 if kind == "aggregate" else 8

    def step(fast):
        model = deepcopy(base).train()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
        start = parameters_to_vector(model.parameters()).detach().clone()
        preds, halts = {}, {}
        total = 0.0
        if fast:
            for ids, g, y, halt in cache.get(index):
                p, a = forward(model, g)
                value = loss_sum((p, a), y, halt) / width
                value.backward()
                total += float(value.detach())
                for j, k in enumerate(ids):
                    preds[k] = p[j].detach()
                    if a is not None:
                        halts[k] = a[j].detach()
        else:
            for k, (x, y, halt) in enumerate(ds.examples(index, kind)):
                p, a = model(tensors(x, device, kind))
                value = (
                    objective(
                        (p, a),
                        torch.as_tensor(y, device=device),
                        torch.as_tensor(halt, device=device) if halt is not None else None,
                    )
                    / width
                )
                value.backward()
                total += float(value.detach())
                preds[k] = p.detach()
                if a is not None:
                    halts[k] = a.detach()
        grads = (
            parameters_to_vector(
                [p.grad if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
            )
            .detach()
            .clone()
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

        def ordered(data):
            return torch.stack([data[k] for k in range(width)]) if data else start.new_zeros(1)

        return (
            ordered(preds),
            ordered(halts),
            total,
            grads,
            parameters_to_vector(model.parameters()).detach() - start,
        )

    a, b = step(False), step(True)
    return dict(
        prediction=float((a[0] - b[0]).abs().max()),
        auxiliary=float((a[1] - b[1]).abs().max()),
        loss=abs(a[2] - b[2]),
        grad_rel=relative(a[3], b[3]),
        update_rel=relative(a[4], b[4]),
    )


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def run(data):
    device = device_for(False)
    torch.set_num_threads(1)
    rows = open_bundle(data, smoke=True)
    info = json.loads((data / "manifest.json").read_bytes())
    if any(r["fold"] == 1 for r in rows) or not info["excluded"]:
        raise ValueError("Only training groups allowed")
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["group"], []).append(i)
    train = [i for members in groups.values() for i in members]
    gpu = torch.cuda.get_device_properties(0)
    emit(
        "device",
        name=gpu.name,
        memory=gpu.total_memory,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        manifest=sha(data / "manifest.json"),
        maps=len(train),
        groups=len(groups),
        excluded=info["excluded"],
        limits=LIMITS,
    )
    for index, kind in enumerate(NETS):
        gc.collect()
        torch.cuda.empty_cache()
        ds = Dataset(data, rows, kind.endswith("_geometry"), kind)
        stats = statistics(x for i in train for x in ds.data[i])
        order = sorted(train, key=lambda i: len(ds.data[i][0]["road"]))
        torch.manual_seed(71)
        base = Predictor(kind, stats).to(device)
        cache = BatchCache(ds, kind, device)
        for sample in (order[len(order) // 2], order[-1]):
            errors = check(ds, sample, base, cache, device)
            emit(
                "equality",
                model=kind,
                roads=len(ds.data[sample][0]["road"]),
                passed=all(errors[k] <= v for k, v in LIMITS.items()),
                **errors,
            )
        del cache
        # Alternate which implementation runs first to balance warm-up effects.
        for fast in [False, True] if index % 2 == 0 else [True, False]:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = deepcopy(base)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
            cache = BatchCache(ds, kind, device) if fast else None
            rng = np.random.default_rng(71)
            times = []
            for trial in range(4):
                permutation = rng.permutation(len(groups))
                start = now()
                epoch(model, opt, ds, groups, device, kind, permutation, cache)
                times.append(now() - start)
            emit(
                "epochs",
                model=kind,
                fast=fast,
                first=times[0],
                seconds=times[1:],
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                builds=cache.builds if fast else 0,
            )
            del cache, model, opt
        ds = base = None
    emit("done", models=len(NETS))
