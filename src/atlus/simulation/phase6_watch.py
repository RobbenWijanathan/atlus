"""Local verification and reporting. Never dispatches GPU work or opens reserves."""

import datetime
import json
import time
import torch
from .phase6_validate import replay, verify
from .phase6_score import GPU
from .phase6_evaluate import evaluate
from .r4p6_data import ROOT, Panel, sha, schedule


def watch():
    torch.set_num_threads(2)
    p = Panel()
    manifest = ROOT / "receipts.json"
    jobs = schedule("T") + schedule("NCG")
    receipt = {}
    last = ""
    deadline = datetime.datetime.fromisoformat("2026-12-19T16:00:00+07:00").timestamp()
    while time.time() < deadline:
        for tier, k, f, s in jobs:
            task = f"{tier}{k}{f}-{s}"
            folder = (ROOT / "fits" if k == "T" else GPU) / task
            hist = folder / "history.json"
            if not hist.exists() or (f and not (folder / "predictions.npz").exists()):
                continue
            if task in receipt and receipt[task]["receipt"] == sha(hist):
                continue
            receipt[task] = replay(p, k, f, s)
            temp = manifest.with_suffix(".tmp")
            temp.write_text(json.dumps(receipt, indent=2))
            temp.replace(manifest)
        kinds = "".join(k for k in "TNCGD" if all(f"B{k}{f}-71" in receipt for f in (1, 2, 3)))
        if kinds and kinds != last:
            evaluate(kinds)
            last = kinds
        if (GPU / "hold.json").exists():
            raise RuntimeError("Remote hold")
        if (GPU / "complete.json").exists():
            status = json.loads((GPU / "complete.json").read_bytes())
            for name, digest in status["files"].items():
                if sha(GPU / name) != digest:
                    raise ValueError(name)
            if len(receipt) + len(status.get("skipped", [])) != len(jobs):
                raise ValueError("Missing task")
            for key in "TNCG":
                if f"B{key}0-173" in receipt:
                    verify("B" + key)
            print("Verified all returned fits", flush=True)
            return
        time.sleep(25)


if __name__ == "__main__":
    watch()
