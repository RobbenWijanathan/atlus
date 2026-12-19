"""R3 remote queue, independent of the local Colab client between checkpoints."""

import json
import time
import zipfile
import shutil
from pathlib import Path

import numpy as np
import torch

from .ann_v2_bundle import average, dump, open_bundle, sha
from .ann_v2_r3_inputs import policies, batch
from .ann_v2_r3_train import initialize, resume, save_state, epoch, lower_bound
from .ann_v2_r3_models import predict_map
from .ann_v2_models import statistics
from .ann_v2_train import partition


def grid():
    return {
        f"r3_{kind}-f{f}-s{s}": (kind, f, s)
        for f in range(1, 6)
        for s in (71, 72, 73)
        for kind in ("vision", "graph")
    }


def decision(rows, records, kind, threshold):
    errors = {}
    for fold in range(1, 6):
        keys = [f"r3_{kind}-f{fold}-s{s}" for s in (71, 72, 73)]
        if not all(k in records for k in keys):
            continue
        cohort = [r["group"] for r in rows if r["fold"] == fold]
        residual = np.mean([records[k]["errors"] for k in keys], axis=0)
        for g, e in zip(cohort, residual, strict=True):
            errors.setdefault(g, []).append(e**2)
    losses = [np.mean(v) for v in errors.values()]
    floor = lower_bound(losses)
    seconds = sum(v["seconds"] for k, v in records.items() if k.startswith("r3_" + kind + "-"))
    return dict(
        groups=len(errors),
        bound=floor,
        seconds=seconds,
        reason="futility"
        if floor > threshold and len(errors) < 96
        else "time budget"
        if seconds >= 14400 and len(errors) < 96
        else "",
    )


def qualify(model, examples, device):
    model.eval()
    with torch.no_grad():
        a = model(batch(examples, model.encoder, device))
        b = torch.cat([model(batch([x], model.encoder, device)) for x in examples])
        torch.testing.assert_close(a, b, rtol=0, atol=2e-5)
        return float((a - b).abs().max())


def campaign(root, base, spec, tasks, restore, prior, smoke=False):
    torch.set_num_threads(1)
    device = "cpu" if smoke else "cuda"
    if not smoke and not torch.cuda.is_available():
        raise RuntimeError("No Colab GPU")
    if not smoke:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    data = base / "data"
    rows = open_bundle(data)
    if sha(data / "manifest.json") != spec["manifest"]:
        raise ValueError("Manifest mismatch")
    if smoke:
        rows = [
            min(
                (r for r in rows if r["fold"] == f),
                key=lambda r: (data / r["city"] / "x.npz").stat().st_size,
            )
            for f in range(1, 6)
        ]
    out = base / ("smoke" if smoke else "results")
    out.mkdir(exist_ok=True)
    dump(out / "experiment.json", spec)
    state = dict(
        experiment=spec,
        active=None,
        done={},
        finished=False,
        skipped={},
        device=torch.cuda.get_device_name() if not smoke else "cpu",
        current=None,
        torch=str(torch.__version__),
        screen={},
        phase="loading",
        parity={},
    )

    def publish():
        state["updated"] = time.time()
        dump(root / "progress.json", state)

    publish()
    cache = {}
    catalog = {}
    records = dict(prior)
    actual = []
    ys = []
    for r in rows:
        with np.load(data / r["city"] / "y.npz") as f:
            actual.append(f["labels"][:, 3, :, 0, 0].astype(float).mean() * 100)
            ys.append(average(f["labels"]).astype("f"))

    def snapshot(task, path, j):
        dest = root / f"{task}-epoch{j}.bin"
        tmp = dest.with_suffix(".partial")
        shutil.copyfile(path, tmp)
        tmp.replace(dest)
        state["active"] = [task, j, sha(dest)]
        publish()

    def fit(task, kind, fold, seed, spent):
        state.update(current=task, active=None, phase="preparing")
        publish()
        if not smoke:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        key = (kind, fold)
        if kind not in catalog:
            catalog[kind] = {
                i: (list(policies(data / r["city"], kind)), ys[i]) for i, r in enumerate(rows)
            }
        arrays = catalog[kind]
        groups, test = partition(rows, fold)
        if key not in cache:
            cache[key] = statistics(
                x for members in groups.values() for i in members for x in arrays[i][0]
            )
        identity = dict(spec, kind="r3_" + kind, seed=seed, fold=fold)
        folder = out / task
        folder.mkdir(exist_ok=True)
        path = folder / "resume.pt"
        if task in restore and not path.exists():
            upload = root / (task + ".bin")
            if sha(upload) != restore[task]:
                raise ValueError("Changed upload")
            shutil.copyfile(upload, path)
        if path.exists():
            model, opt, rng, start, seconds = resume(path, identity, device)
            if not 0 < start <= spec["epochs"]:
                raise ValueError("Wrong resume epoch")
            snapshot(task, path, start)
        else:
            model, opt, rng = initialize(kind, cache[key], seed, device)
            start, seconds = 0, 0.0
        count = sum(p.numel() for p in model.parameters())
        if count != spec["parameters"][kind]:
            raise ValueError("R3 parameter mismatch")
        if kind not in state["parity"]:
            indices = [i for members in groups.values() for i in members]
            chosen = max(indices, key=lambda i: len(arrays[i][0][0]["road"]))
            state["parity"][kind] = qualify(model, arrays[chosen][0][:2], device)
        state.update(phase="training", epoch=start, seconds=seconds)
        publish()
        began = time.monotonic()
        gpu_cache = None if smoke else {}
        for j in range(start + 1, spec["epochs"] + 1):
            epoch(model, opt, arrays, groups, rng, 2 if smoke else 8, gpu_cache)
            if j % 5 == 0 or j == spec["epochs"]:
                if not smoke:
                    torch.cuda.synchronize()
                elapsed = seconds + time.monotonic() - began
                save_state(path, identity, j, model, opt, rng, elapsed)
                peak = 0 if smoke else torch.cuda.max_memory_allocated()
                state.update(epoch=j, seconds=elapsed, peak=peak)
                snapshot(task, path, j)
                if peak > 12 * 1024**3 or (spent + elapsed >= 14400 and j < spec["epochs"]):
                    return None
        gpu_cache = None
        preds = np.stack([predict_map(model, arrays[i][0], 4).cpu().numpy() for i in test])
        clone, _, _, _, elapsed = resume(path, identity, device)
        np.testing.assert_allclose(
            predict_map(clone, arrays[test[0]][0], 2).cpu().numpy(), preds[0], rtol=0, atol=2e-5
        )
        if not np.isfinite(preds).all() or preds.min() < 0 or preds.max() > 1:
            raise ValueError("Invalid outputs")
        np.savez_compressed(folder / "oof.npz", indices=np.array(test), pred=preds)
        errors = preds[:, :, 3, 0].astype(float).mean(1) * 100 - np.asarray(actual)[test]
        rec = dict(
            identity=identity,
            seconds=elapsed,
            parameters=count,
            errors=errors.tolist(),
            predictions=sha(folder / "oof.npz"),
            checkpoint=sha(path),
            device=state["device"],
            torch=state["torch"],
        )
        dump(folder / "fit.json", rec)
        archive = root / (task + ".zip")
        tmp = archive.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w") as z:
            z.write(out / "experiment.json", "experiment.json")
            for leaf in ("fit.json", "oof.npz", "resume.pt"):
                z.write(folder / leaf, task + "/" + leaf)
        tmp.replace(archive)
        state["done"][task] = sha(archive)
        state.update(active=None, current=None)
        return rec

    try:
        for task in tasks:
            kind, fold, seed = grid()[task]
            check = decision(rows, records, kind, spec["threshold"])
            state["screen"][kind] = check
            if check["reason"]:
                state["skipped"][task] = check["reason"]
                continue
            rec = fit(task, kind, fold, seed, check["seconds"])
            if rec is None:
                state.update(phase="resource limit", finished=True)
                publish()
                return
            records[task] = rec
            state["screen"][kind] = decision(rows, records, kind, spec["threshold"])
            publish()
        state.update(phase="complete", finished=True)
        publish()
    except Exception:
        import traceback

        state.update(phase="failed", failure=traceback.format_exc()[-2000:])
        publish()
        raise
