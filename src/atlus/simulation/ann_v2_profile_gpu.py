"""Disposable Colab profiling, with no saved parameter updates."""

import hashlib
import io
import json
import time
import numpy as np
import torch

if "Predictor" not in globals():
    from .ann_v2_models import NETS, Predictor, objective, prepare, statistics, tensors


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def emit(tag, row):
    print(tag, json.dumps(row, separators=(",", ":")), flush=True)


def measure(kind, x, stats, y, aux, aggregate, steps=7):
    torch.manual_seed(71)
    model = Predictor(kind, stats).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    if kind == "aggregate":
        x = dict(summary=aggregate)
    y = torch.as_tensor(y, device="cuda")
    aux = torch.as_tensor(aux, device="cuda") if kind == "aux" else None
    elapsed = []
    for i in range(steps + 2):
        optimizer.zero_grad(set_to_none=True)
        if i == 2:
            torch.cuda.reset_peak_memory_stats()
        start = sync()
        graph = tensors(x, "cuda", kind)
        loaded = sync()
        pred = model(graph)
        loss = objective(pred, y, aux)
        forward = sync()
        loss.backward()
        backward = sync()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        finish = sync()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        if i >= 2:
            elapsed.append(
                [
                    loaded - start,
                    forward - loaded,
                    backward - forward,
                    finish - backward,
                    finish - start,
                ]
            )
        del graph, pred, loss
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.eval()
    with torch.inference_mode():
        graph = tensors(x, "cuda", kind)
        inference = []
        for i in range(steps + 2):
            start = sync()
            pred = model(graph)
            duration = sync() - start
            if i >= 2:
                inference.append(duration * 1000)
    ms = np.asarray(elapsed) * 1000
    return dict(
        model=kind,
        parameters=sum(p.numel() for p in model.parameters()),
        peak_mib=round(peak, 2),
        prep_forward_backward_update_total_ms=np.median(ms, 0).round(3).tolist(),
        total_p90_ms=round(float(np.percentile(ms[:, -1], 90)), 3),
        inference_ms=round(float(np.median(inference)), 3),
    )


def main(payload):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_properties(0)
    emit(
        "AT_DEVICE",
        dict(
            gpu=gpu.name,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            memory_mib=gpu.total_memory / 2**20,
            checksum=hashlib.sha256(payload).hexdigest(),
        ),
    )
    samples = []
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        for n in ("median", "largest"):
            sample = {k[len(n) :]: f[k] for k in f.files if k.startswith(n)}
            sample["xy"] = np.empty((int(sample.pop("nodes")), 0))
            samples.append(sample)
    for geometry in (False, True):
        views = [prepare(x, geometry) for x in samples]
        stats = statistics(views)
        for name, x in zip(("median", "largest"), views):
            for kind in NETS:
                if kind.endswith("_geometry") != geometry:
                    continue
                torch.cuda.empty_cache()
                try:
                    row = measure(
                        kind,
                        x,
                        stats,
                        x["overall"] if kind == "aggregate" else x["label"],
                        x["halt"],
                        x["agg_features"],
                    )
                    row.update(sample=name, roads=len(x["road"]), visits=len(x["paths"]))
                    emit("AT_PROFILE", row)
                except torch.cuda.OutOfMemoryError:
                    emit("AT_OOM", dict(model=kind, sample=name))
    emit("AT_DONE", dict(expected=len(NETS) * len(samples)))
