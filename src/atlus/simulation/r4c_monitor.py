"""Read-only CPU monitoring of the R4C queue. Never score assessment folds early."""

import argparse
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from .r4b_data import Panel, digest
from .r4b_train import Batch, Model, predict, stop_score

ROOT = Path("dataset/outputs/colab-v2/r4c")
JOBS = [f"{k}{fold}-71" for fold in range(1, 4) for k in "VG"]
WIB = timezone(timedelta(hours=7))
DEADLINE = datetime(2026, 12, 21, tzinfo=WIB)
REPORT = ROOT / "monitor"


def atomic(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def forecast(jobs, now, cap=120, factor=1.2):
    rates = {}
    for kind in "VG":
        selected = [v for k, v in jobs.items() if k.startswith(kind)]
        if not selected:
            return None
        rates[kind] = sum(v["seconds"] for v in selected) / sum(v["epoch"] for v in selected)
    remaining = 0
    for name in JOBS:
        j = jobs.get(name, {})
        if not j.get("finished"):
            epoch = j.get("epoch", 0)
            target = 160 if epoch >= 120 and not j.get("reason") else cap
            remaining += 60 + factor * max(0, target - epoch) * rates[name[0]]
    return now + timedelta(seconds=remaining)


def verified(folder, signature):
    for f in sorted(folder.glob("*.pt"), reverse=True):
        if digest(f) != f.stem.split("-")[-1]:
            continue
        state = torch.load(f, map_location="cpu", weights_only=True)
        n = len(state["train"])
        if (
            state["signature"] != signature
            or n != int(f.name[:3])
            or n != len(state["seconds"])
            or n != max(state["history"])
            or not np.isfinite(state["train"]).all()
            or not np.isfinite(list(state["history"].values())).all()
        ):
            raise ValueError("Unexpected checkpoint " + str(f))
        return state


def metrics(panel, ids, y, delta):
    main = panel.primary[ids]
    service = np.abs(y[:, :, :3] - panel.y[ids, :, :3]).mean(1)
    edit = np.abs(delta - panel.delta[ids])
    return [
        float(100 * x)
        for x in (
            panel.average(ids[main], service[main, 0]),
            panel.average(ids[main], edit[main]),
            panel.average(ids, service[:, 2]),
            panel.average(ids, edit),
        )
    ]


def diagnostic(p, job, state):
    kind, fold = state["signature"][:2]
    fit, stop, _ = p.split(fold)
    best = min(state["history"], key=state["history"].get)
    file = REPORT / f"{job}-{best:03d}.json"
    if file.exists():
        old = json.loads(file.read_text())
        if old["signature"] == state["signature"] and old["score"] == state["history"][best]:
            return old
    model = Model(kind, p.common.shape[-1], p.change.shape[-1])
    model.load_state_dict(state["best"])
    batch = Batch(p, fit, kind)
    pred = predict(model, batch, stop)
    batch.arrays.cache_clear()
    score = stop_score(p, **pred)
    if abs(score - state["history"][best]) > 0.0005:
        raise ValueError(f"CPU replay diverged on {job} at {best}")
    from catboost import CatBoostRegressor
    from .r4b_trees import design, decode

    trees = p.root / f"T{fold}"
    tree = CatBoostRegressor()
    tree.load_model(str(trees / "global.cbm"))
    x, _, _, off = design(p, stop, "global")
    y = decode("global", tree.predict(x, thread_count=2), off)
    d = y[:, 1, 0] - y[:, 0, 0]
    if json.loads((trees / "history.json").read_text())["direct"]:
        tree.load_model(str(trees / "pair.cbm"))
        x, _, _, off = design(p, stop, "pair")
        d = decode("pair", tree.predict(x, thread_count=2), off)[:, 0]
    static = p.common[stop, :, :3]
    result = dict(
        signature=state["signature"],
        score=state["history"][best],
        epoch=best,
        model=metrics(p, stop, pred["y"], pred["delta"]),
        tree=metrics(p, stop, y, d),
        static=metrics(p, stop, static, static[:, 1, 0] - static[:, 0, 0]),
    )
    atomic(file, json.dumps(result))
    return result


def snapshot(p):
    root = ROOT / "returned"
    status = json.loads((root / "progress.json").read_bytes())
    hashes = [digest(p.root / "manifest.json")] + [
        digest(Path(__file__).with_name("r4b_" + n + ".py")) for n in ("models", "train", "data")
    ]
    jobs = {}
    for job in JOBS:
        folder = root / job
        state = verified(folder, [job[0], int(job[1]), 71, *hashes])
        if not state:
            continue
        finished = job in status["finished"] and all(
            (folder / n).exists() and digest(folder / n) == status["files"].get(job + "/" + n)
            for n in ("history.json", "predictions.npz")
        )
        history = state["history"]
        n = len(state["train"])
        jobs[job] = dict(
            epoch=n,
            seconds=sum(state["seconds"]),
            peak=max(state["peak"]) / 1e6,
            latest=history[n],
            best=min(history, key=history.get),
            loss=np.mean(state["train"][-5:]),
            history=history,
            finished=finished,
            reason=state["done"],
        )
        try:
            jobs[job]["errors"] = diagnostic(p, job, state)
        except Exception as exc:
            jobs[job]["warning"] = str(exc)
    now = datetime.now(WIB)
    age = max(0, now.timestamp() - status["updated"])
    stale = status["phase"] != "complete" and age > 300
    problems = [v["warning"] for v in jobs.values() if "warning" in v]
    if status.get("epoch", 0) > jobs.get(status.get("task"), {}).get("epoch", 0):
        problems.append("Latest reported epoch is ahead of verified local saves.")
    done = sum(v["finished"] for v in jobs.values())
    phase = "CHECK CONNECTION" if stale else status["phase"]
    if status["phase"] == "failed":
        phase = "FAILED"
    lines = [
        "# Phase 4C · Training checkpoints",
        "",
        f"{now:%a %d %b %H:%M:%S} WIB · {status['device']} · {phase} · {done}/6 fits verified · telemetry age {age:.0f} s",
        "",
    ]
    if not stale and status["phase"] == "training":
        for label, cap, factor in [("Planning estimate", 120, 1.2), ("Slower scenario", 160, 1.5)]:
            eta = forecast(jobs, now, cap, factor)
            if eta:
                margin = (DEADLINE - eta).total_seconds() / 3600
                lines.append(
                    f"- {label} finishes {eta:%a %d %b %H:%M} WIB, {margin:.1f} h of margin before Monday starts."
                )
                if label == "Slower scenario" and eta.date() >= DEADLINE.date() - timedelta(days=1):
                    lines.append(
                        "**Schedule warning. The slower case reaches the Sunday reporting reserve.**"
                    )
    lines += [
        "",
        "Rates include periodic stop evaluation. Planning assumes 120 epochs with 20% extra time. "
        "The slower case uses 160 and 50% extra. Both include one minute per pending fit. "
        "They exclude outages, future replications, final refits, reserved evaluation and writing. "
        "The target is 00:00 WIB on 21 December 2026.",
        "",
        "| Fit | Saved epoch | Best epoch | Train loss, last 5 | Latest stop score | Best score | s/epoch | Epochs/min | Elapsed min | Peak MB | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for k, v in jobs.items():
        rate = v["seconds"] / v["epoch"]
        label = v["reason"] or "in progress"
        if v["reason"] and not v["finished"]:
            label += " (awaiting outputs)"
        lines.append(
            f"| {k} | {v['epoch']} | {v['best']} | {v['loss']:.5f} | {v['latest']:.4f} | "
            f"{v['history'][v['best']]:.4f} | {rate:.2f} | {60 / rate:.1f} | {v['seconds'] / 60:.1f} | {v['peak']:.0f} | {label} |"
        )
    lines += [
        "",
        "## Best checkpoint on the 20 stopping bases in each fold",
        "",
        "Lower is better. The first two errors cover the primary demand panel. The last two cover all scenarios. "
        "Each checkpoint was chosen on these bases, so these figures are optimistic. Compare on all three assessment folds only after the six runs finish.",
        "",
        "| Fit | Candidate | Service points | Edit points | Completion pp | All edits, points |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, v in jobs.items():
        if "errors" in v:
            for label in ("model", "tree", "static"):
                lines.append(
                    f"| {k} | {label} | "
                    + " | ".join(f"{x:.3f}" for x in v["errors"][label])
                    + " |"
                )
    lines += [
        "",
        *problems,
        "",
        "## Decision checkpoints",
        "",
        "- Check every five epochs for nonfinite losses, stalls or recovery failures. Best weights are retained.",
        "- Starting at epoch 60 apply the registered plateau rule. At 120 extend only qualifying runs to 160.",
        "- After six fits, use paired assessment errors, uncertainty and completion guardrails to decide on replication. "
        "Keep the 58 validation bases sealed until nominations are frozen.",
        "- Reserve Sunday for final analysis and writing. If the slower scenario reaches Sunday, defer optional work and reassess the remaining schedule.",
    ]
    atomic(REPORT / "status.md", "\n".join(lines) + "\n")
    atomic(
        REPORT / "status.json",
        json.dumps(dict(updated=now.isoformat(), jobs=jobs, phase=phase, age=age), indent=2),
    )
    print(lines[2], flush=True)
    return status["phase"] == "failed" or (status["phase"] == "complete" and done == 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    watch = parser.parse_args().watch
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    p = Panel()
    while datetime.now(WIB) < DEADLINE or not watch:
        try:
            if snapshot(p) or not watch:
                return
        except Exception as exc:
            if not watch:
                raise
            print("Monitor retry", repr(exc), flush=True)
        time.sleep(45)


if __name__ == "__main__":
    main()
