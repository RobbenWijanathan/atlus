"""Resumable C1 dispatch. Single Windows supervisor, one active job per graph."""

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import defaultdict
from .c1_graphs import ROOT, paths, save, seed, d
from .c1_plan import check
from .c1_simulate import RUNS, ORDER, simulate, signature, trial

FREEZE = dt.datetime.fromisoformat("2026-12-19T16:00:00+07:00").timestamp()


def free_gb():
    stat = (ctypes.c_ulonglong * 8)()
    stat[0] = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(stat):
        raise OSError("Memory status")
    return stat[2] / 1e9


def lock_id():
    return hashlib.sha256(json.dumps(signature(), sort_keys=True).encode()).hexdigest()


V1 = "c5fd445d747cbbadddeee3a7f9c1fc33886a9fb6450e35d1358d3c934478c461"


def verify_v1():
    old = signature()
    old["c1_simulate"] = d.sha(ROOT / "v1_simulate.py")
    if hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest() != V1:
        raise ValueError("Unexpected legacy campaign")


def existing(r, m, lock):
    folder = RUNS / r["id"]
    count = 0
    for i in range(len(ORDER)):
        path = folder / f"{i}.json"
        if not path.exists():
            break
        rec = json.loads(path.read_bytes())
        if rec["lock"] == V1:
            verify_v1()
        expect = dict(trial(r, i), graph=m["graph"], lock=V1 if rec["lock"] == V1 else lock)
        if any(rec[k] != v for k, v in expect.items()) or rec["sha"] != d.sha(folder / f"{i}.zip"):
            raise ValueError("Changed trial " + str(path))
        if rec["warnings"]:
            return -1
        count += 1
    return count


def priority(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["kind"], r["band"], r["split"]].append(r)
    rank = {}
    for key, items in groups.items():
        items.sort(key=lambda r: r["area"] if r["kind"] == "full" else seed(r["id"] + "order"))
        for i, r in enumerate(items):
            rank[r["id"]] = (i, 0 if r["kind"] == "full" else 1, r["band"], r["id"])
    return rank


def publish_progress(state):
    # Windows can deny atomic replacement while a status reader has the file open.
    # Receipts remain authoritative. A busy progress file must not end dispatch.
    for attempt in range(8):
        try:
            save(ROOT / "progress.json", state)
            return True
        except PermissionError as exc:
            if attempt == 7:
                print("Progress update deferred", repr(exc), flush=True)
                return False
            time.sleep(min(0.025 * 2**attempt, 0.5))


def run(workers):
    frozen = lock_id()
    lock = ROOT / "label_lock.json"
    if lock.exists() and json.loads(lock.read_bytes())["lock"] != frozen:
        if json.loads(lock.read_bytes())["lock"] != V1:
            raise ValueError("C1 code or input drift")
        verify_v1()
    save(lock, dict(lock=frozen, files=signature()))
    plan = json.loads((ROOT / "plan.json").read_bytes())
    check(plan)
    rows = [r for r in plan if r["split"] in ("train", "validation")]
    rank = priority(rows)
    lookup = {r["id"]: r for r in rows}
    active, progress, arcs = {}, {}, {}
    waiting = {r["id"]: r for r in rows}
    seen = {}

    def update():
        for k, r in list(waiting.items()):
            path = paths(r)[0]
            if not path.exists():
                continue
            meta = json.loads(path.read_bytes())
            del waiting[k]
            if meta["row"] != r:
                raise ValueError(k)
            error = RUNS / k / "error.json"
            if error.exists():
                info = json.loads(error.read_bytes())
                if info["lock"] == V1 and info["error"] == "ValueError('Untraceable warning')":
                    error.rename(error.with_name("v1_held.json"))
            if not meta["ok"] or error.exists():
                progress[k] = -1
                continue
            if seen.setdefault(meta["graph"], k) != k:
                raise ValueError("Repeated graph identity " + k)
            arcs[k] = meta["arcs"]
            progress[k] = existing(r, meta, frozen)

    update()
    last = 0
    with ProcessPoolExecutor(workers) as pool:
        while True:
            if waiting and time.time() - last > 30:
                update()
                last = time.time()
            pause = (ROOT / "PAUSE").exists() or time.time() >= FREEZE
            busy = {r["id"] for r in active.values()}
            # Equal opportunity for each split and size class. Finish matched repeats first.
            choices = [
                r for r in rows if 0 <= progress.get(r["id"], -1) < 10 and r["id"] not in busy
            ]
            choices.sort(key=lambda r: (progress[r["id"]] >= 4, rank[r["id"]]))
            if not pause:
                available = free_gb()
                heavy = any(arcs[k] > 30000 for k in busy)
                slow = lambda k: arcs[k] > 10000 or lookup[k]["km"] > 10
                nslow = sum(slow(k) for k in busy)
                for r in choices:
                    if len(active) >= workers:
                        break
                    k = r["id"]
                    if (
                        slow(k)
                        and nslow >= max(1, workers // 2)
                        and any(not slow(x["id"]) for x in choices)
                    ):
                        continue
                    need = 0.8 + arcs[k] * 0.000020
                    if available < need + 3 or (heavy and arcs[k] > 30000):
                        continue
                    active[pool.submit(simulate, r, progress[k], frozen)] = r
                    nslow += int(slow(k))
                    available -= need
                    heavy |= arcs[k] > 30000
            publish_progress(
                dict(
                    updated=time.time(),
                    active=[r["id"] for r in active.values()],
                    pending_graphs=len(waiting),
                    steps=progress,
                    paused=pause,
                    deadline=FREEZE,
                )
            )
            if not active:
                if pause or (not waiting and not choices):
                    break
                time.sleep(12)
                continue
            ready, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
            for f in ready:
                r = active.pop(f)
                k = r["id"]
                try:
                    rec = f.result()
                    if rec["warnings"]:
                        raise ValueError("Runtime warnings in archived job")
                    progress[k] += 1
                    print(k, progress[k], round(rec["elapsed"], 2), flush=True)
                except Exception as exc:
                    from concurrent.futures.process import BrokenProcessPool

                    if isinstance(exc, BrokenProcessPool):
                        raise
                    folder = RUNS / k
                    folder.mkdir(exist_ok=True, parents=True)
                    save(
                        folder / "error.json", dict(step=progress[k], error=repr(exc), lock=frozen)
                    )
                    print("HELD", k, progress[k], repr(exc), flush=True)
                    progress[k] = -1


if __name__ == "__main__":
    import msvcrt

    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=4)
    with (ROOT / "queue.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        run(cli.parse_args().workers)
