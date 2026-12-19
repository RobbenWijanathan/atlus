"""Run a whole fold on the local NVIDIA GPU. Resume atomically, keep completed work."""

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path
import numpy as np

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from .p7_data import Panel, ROOT, sha
from .p7_train import cache, fit
from .p7_check import check

DEADLINE = dt.datetime(2026, 12, 19, 9, tzinfo=dt.timezone.utc).timestamp()


def locked():
    lock = json.loads((ROOT / "lock-b.json").read_bytes())
    for name, h in lock.items():
        if sha(Path(name)) != h:
            raise ValueError("Changed release " + name)


def main(fold):
    locked()
    root = ROOT / "gpu"
    root.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    print(
        torch.__version__,
        torch.cuda.get_device_name(),
        torch.cuda.get_device_capability(),
        flush=True,
    )
    p = Panel()
    maps = cache(p)
    check(p, maps, "cuda")
    status = root / f"fold{fold}.json"

    def report(**record):
        record.update(
            timestamp=time.time(),
            fold=fold,
            device=torch.cuda.get_device_name(),
            version=str(torch.__version__),
            numpy=np.__version__,
            panel=p.signature,
        )
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(status)
        print(record["task"], record["epoch"], record["phase"], record.get("p90"), flush=True)

    def save(path, state):
        if sha(path) != path.stem.split("-")[-1]:
            raise IOError("Local checkpoint drift")
        times = state["seconds"]
        report(
            task=task,
            epoch=state["epoch"],
            phase="training",
            step=state["step"],
            best=state["best"],
            stop=state["score"],
            checkpoint=path.name,
            peak=torch.cuda.max_memory_allocated(),
            p50=float(np.median(times)) if times else None,
            p90=float(np.percentile(times, 90)) if times else None,
            latest=state["passes"][-1] if times else None,
        )
        if (ROOT / "PAUSE").exists() or time.time() >= DEADLINE:
            raise SystemExit("Paused after verified checkpoint")

    for kind in "GLQ":
        task = f"B{kind}{fold}-71"
        folder = root / task
        if (ROOT / "PAUSE").exists() or time.time() >= DEADLINE:
            return
        if not (folder / "history.json").exists():
            torch.cuda.reset_peak_memory_stats()
            report(task=task, epoch=0, phase="starting")
            fit(p, maps, root, "B", kind, fold, 71, "cuda", save)
        h = json.loads((folder / "history.json").read_bytes())
        if (
            h["signature"][:2] != [p.signature, task]
            or sha(folder / "predictions.npz") != h["predictions"]
        ):
            raise ValueError("Receipt drift")
        report(task=task, epoch=h["epoch"], phase="completed", best=h["best"], stop=h["score"])
    first, second = [json.loads((root / f"B{k}{fold}-71/history.json").read_bytes()) for k in "LQ"]
    if first["init"] != second["init"]:
        raise ValueError("Unmatched models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", required=True, type=int, choices=(1, 2, 3))
    main(parser.parse_args().fold)
