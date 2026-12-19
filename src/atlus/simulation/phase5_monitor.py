"""Verify mirrored training-only scores and evaluate matched folds together. No reserve access."""

import json
import time
import traceback
from pathlib import Path
from .r4p5_data import Panel, ROOT, sha, stopping, schedule
from .r4p5_train import predict, cache, torch
from .phase5_evaluate import evaluate, GPU
from .phase5_score import load


def verify(folder, p, maps):
    key = folder.name[:2]
    fold = int(folder.name[2])
    hist = json.loads((folder / "history.json").read_bytes())
    model, signature = load(folder, key)
    if p.signature != signature:
        raise ValueError("Signature drift")
    row = dict(task=folder.name, best=hist["best"], passes=hist["epoch"], reason=hist["done"])
    if fold:
        ids = p.split(fold)[1]
        x = torch.tensor(p.x[key[0]])
        raw = predict(model, x, maps, ids, "cpu")["raw"]
        error = abs(stopping(p, ids, raw, key[0]) - hist["score"])
        if error > 0.0005:
            raise ValueError(f"Checkpoint mismatch {folder.name} {error}")
        row["replay_gap"] = error
    return row


def watch():
    p = Panel()
    maps = cache(p)
    checked = {}
    pending = {f"{tier}{k}{f}-{s}" for tier, k, f, s in schedule("NCG") if f}
    evaluated = False
    while True:
        done = (GPU / "complete.json").exists()
        if (GPU / "hold.json").exists():
            raise RuntimeError("Campaign paused")
        status = GPU / ("complete.json" if done else "progress.json")
        if status.exists():
            record = json.loads(status.read_bytes())
            for task in record["finished"]:
                if task in checked:
                    continue
                folder = GPU / task
                required = ["history.json"] + (["predictions.npz"] if task[2] != "0" else [])
                if any(not (folder / n).exists() for n in required):
                    continue
                if not all(sha(folder / n) == record["files"][task + "/" + n] for n in required):
                    raise ValueError("Changed mirror")
                checked[task] = verify(folder, p, maps)
                print(checked[task], flush=True)
                tmp = ROOT / "verified.tmp"
                tmp.write_text(json.dumps(checked, indent=2))
                tmp.replace(ROOT / "verified.json")
            if not evaluated and pending <= checked.keys():
                evaluate()
                evaluated = True
            if done:
                if not evaluated or set(checked) != set(record["finished"]):
                    raise RuntimeError("Missing completed fit")
                break
        time.sleep(45)


if __name__ == "__main__":
    watch()
