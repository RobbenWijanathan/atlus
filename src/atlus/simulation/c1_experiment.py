"""One source-safe launcher for the promoted models and the matched comparison."""

import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from .c1_train import latest, signature, sha
from .c1_protocol import ARMS, KINDS, Dataset, fit
from .c1_release import (
    ROOT,
    HOME,
    BASE,
    MILESTONES,
    guard,
    release,
    matrix,
    read,
    pin,
    location,
    check_task,
)
from .c1_evaluation import compare, verify, verified, selected
from .c1_continue import initialize
from .c1_stage import stage
from .c1_watch import FREEZE


def promote(folder, job):
    """Rebind verified audit outputs to the production panel only after exact parity checks."""
    root = ROOT / "audit" / "anchor200"
    kind = job["kind"]
    prev = read(root / "assignment.json")
    panel = Path(job["panel"])
    base = Path(prev["panel"])
    old, new = read(base / "panel.json"), read(panel / "panel.json")
    if (
        kind not in ("C", "G")
        or job["seed"] != prev["seed"]
        or new["track"] != "promoted"
        or new["milestone"] != 200
        or sha(base / "panel.json") != prev["digest"]
        or any(old[k] != new[k] for k in ("snapshot", "adapter", "records", "milestone"))
        or any(old["anchor"][k] != new["anchor"][k] for k in ("implementation", "values"))
    ):
        raise ValueError("Audit promotion mismatch")
    src = Path(prev["local"]) if kind == "C" else Path(prev["remote"]) / "returned" / "G-71"
    state, path = selected(base, kind, 71, src)
    receipt = read(root / "comparison.json")[kind]
    if receipt["selected"] != state["selected"] or receipt["epochs"] != state["epoch"]:
        raise ValueError("Wrong audited selection")
    origin = read(BASE / "fit-100" / "assignment.json")
    original = (
        Path(origin["local"]) if kind == "C" else Path(origin["remote"]) / "returned" / "G-71"
    )
    if state["lineage"]["parent"] != sha(latest(original)):
        raise ValueError("Audit warm-start parent drift")
    # Keep the archive immutable. Only the manifest format changes, never the tensors.
    dest = folder / "weights"
    dest.mkdir(exist_ok=True)
    state["lineage"]["promoted_from"] = sha(path)
    state["signature"] = signature(panel, kind, 71) + [False]
    tmp = dest / "promoting.tmp"
    torch.save(state, tmp)
    tmp.replace(dest / f"{state['epoch']:05d}-{sha(tmp)}.pt")
    h = read(src / "history.json")
    h["signature"] = state["signature"]
    pin(dest / "history.json", h)
    shutil.copyfile(src / "predictions.npz", dest / "predictions.npz")
    verify(folder, dest)


def parent_for(n, doc, job):
    if n == 100:
        return None
    prev = MILESTONES[MILESTONES.index(n) - 1]
    folder = location(prev, doc["track"], doc["weighting"], job["arm"], job["kind"], job["seed"])
    if not (folder / "result.json").exists():
        raise ValueError(f"Missing verified {prev} parent: {folder}")
    result = verified(folder)
    return Path(check_task(folder)["panel"]), Path(result["model"]["weights"])


def execute(folder, remote=False):
    job = check_task(folder)
    kind, seed = job["kind"], job["seed"]
    panel = Path(job["panel"])
    doc = read(panel / "panel.json")
    n = doc["milestone"]
    guard(n)
    if (folder / "result.json").exists():
        verified(folder)
        return
    if doc["track"] == "promoted" and n == 200 and kind in ("C", "G"):
        return promote(folder, job)
    if time.time() >= FREEZE:
        raise TimeoutError("C1 dispatch closed")
    if kind == "T":
        return verify(folder)
    parent = parent_for(n, doc, job)
    device = folder / "device.json"
    if device.exists():
        remote = read(device)["remote"]
    pin(device, dict(remote=remote))
    local = folder / "weights"
    initial = None
    if parent is not None:
        old, src = parent
        if latest(src.parent) != src:
            raise ValueError("Selected parent no longer current")
        initial = initialize(
            old, panel, src.parent, folder / "initial" if remote else local, kind, seed
        )
    guard(n)
    if remote:
        file = folder / "remote.json"
        if not file.exists():
            home = stage(panel, kind, restore=initial, seed=seed)
            pin(file, dict(path=str(home), sha=sha(home / "staging.json")))
        ref = read(file)
        home = Path(ref["path"])
        if sha(home / "staging.json") != ref["sha"] or read(home / "staging.json")["panel"] != str(
            panel
        ):
            raise ValueError("Colab job drift")
        if not (home / "returned/complete.json").exists():
            subprocess.run(
                [
                    "pwsh.exe",
                    "-NoProfile",
                    "-File",
                    "tools/colab/Resume-C1.ps1",
                    "-Campaign",
                    home.name,
                ],
                check=True,
            )
        local = home / "returned" / f"{kind}-{seed}"
    else:
        fit(Dataset(panel), kind, seed, local, publish=lambda path, state: guard(n))
    if parent is not None:
        state, _ = selected(panel, kind, seed, local)
        if state["lineage"]["parent"] != sha(src):
            raise ValueError("Restored the wrong parent")
    verify(folder, local)


def launch(
    n,
    track="promoted",
    arms=("mixed",),
    kinds=("G", "C", "N", "T"),
    seed=71,
    weighting="group",
    prepare=False,
    local_only=False,
):
    import msvcrt

    guard(n)
    if (
        track not in ("promoted", "study")
        or not kinds
        or not arms
        or not set(arms) <= set(ARMS)
        or not set(kinds) <= set((*KINDS, "T"))
        or seed < 0
    ):
        raise ValueError("Invalid experiment")
    if track == "promoted" and (tuple(arms) != ("mixed",) or seed != 71 or weighting != "group"):
        raise ValueError("Use study for independent histories and additional seeds")
    if track == "promoted" and n == 100:
        raise ValueError("Historical warm-up only. Use study for the 100-map comparison")
    if weighting == "balanced" and set(arms) != {"mixed"}:
        raise ValueError("Balanced weighting requires mixed training")
    BASE.mkdir(exist_ok=True, parents=True)
    with (BASE / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        # Build every missing same-arm ancestor. Never borrow a mixed model for a pure run.
        for step in MILESTONES:
            if step > n:
                break
            active = list(kinds)
            if step < n:
                active = [k for k in active if k != "T"]
            if track == "promoted" and step == 100:
                active = [k for k in active if k == "N"]
            if not active:
                continue
            guard(step)
            full = release(step, track, weighting)
            jobs = matrix(full, active, arms, seed)
            if prepare:
                print("Prepared", step, len(jobs), "tasks", flush=True)
                continue

            def lane(names, remote=False):
                for (arm, kind), folder in jobs.items():
                    if kind in names:
                        guard(n)
                        execute(folder, remote)

            # Serial fits on each GPU, independent trees on CPU. Only the G lane needs Colab.
            with ThreadPoolExecutor(2) as pool:
                cpu = pool.submit(lane, ("T",))
                gpu = pool.submit(lane, ("G",), True) if not local_only else None
                lane(KINDS if local_only else ("C", "N"))
                cpu.result()
                if gpu:
                    gpu.result()
            tag = "-".join([track, weighting, str(seed), "".join(active), *arms])
            compare(jobs, HOME / f"fit-{step}" / (tag + ".json"))
