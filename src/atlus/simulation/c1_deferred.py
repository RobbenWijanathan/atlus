"""Retry just the approved interrupted synthetic trial after the validation queue."""

import ctypes
import json
import time
from pathlib import Path
from datetime import datetime

ROOT = Path("dataset/outputs/c1")
OUT = ROOT / "interventions"


def read(p):
    return json.loads(p.read_bytes()) if p.exists() else {}


def ready(state, validation, now, ram, commit):
    if state["paused"] or now >= state["deadline"] or (ROOT / "PAUSE").exists():
        return "paused"
    if not validation.get("planned") or len(validation["progress"]) != validation["planned"]:
        return "waiting for paired validation"
    # Prior run reached 29 GB of private memory. Allow for growth and other active work.
    if ram < 18 or commit < 34:
        return "waiting for memory"
    if any(k.endswith("-full") or k.startswith(("s00-7-", "s00-6-")) for k in state["active"]):
        return "waiting for other large trials"
    return "eligible"


def main():
    import msvcrt

    with (OUT / "retry.lock").open("a+b") as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        request = read(OUT / "deferred.json")
        k = request["id"]
        path = ROOT / "labels" / k
        file = path / "error.json"
        saved = read(file)
        if (
            k != "s00-7-train-017"
            or request["step"] != 3
            or saved.get("step") != 3
            or "CalledProcessError(4294967295" not in saved["error"]
            or str(request["seed"]) not in saved["error"]
        ):
            raise ValueError("Unexpected interruption")
        last = None
        while True:
            a = (ctypes.c_ulonglong * 8)()
            a[0] = 64
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(a):
                raise OSError("Memory status")
            state = read(ROOT / "progress.json")
            reason = ready(
                state, read(OUT / "validation.json"), time.time(), a[2] / 1e9, a[4] / 1e9
            )
            if last != reason:
                print(datetime.now(), k, reason, flush=True)
                last = reason
            if reason == "eligible":
                break
            if reason == "paused":
                return
            time.sleep(60)
        from .c1_queue import lock_id, existing, simulate
        from .c1_graphs import paths
        from .c1_checkpoint import verify_record

        lock = lock_id()
        r = next(r for r in read(ROOT / "plan.json") if r["id"] == k)
        meta = read(paths(r)[0])
        if (
            saved != read(file)
            or saved["lock"] != lock
            or k in state["active"]
            or state["steps"][k] != -1
            or r["split"] != "train"
            or existing(r, meta, lock) != 3
            or (path / "3.json").exists()
        ):
            raise ValueError("Deferred job changed")
        # Leave the hold in place during execution so another supervisor cannot duplicate it.
        simulate(r, 3, lock)
        v = verify_record(r, meta, 3, lock, True)
        if not v or saved != read(file):
            raise ValueError("Retry verification failed")
        file.rename(path / "interrupted-step3.json")
        print(datetime.now(), k, "verified", v["sha"], flush=True)


if __name__ == "__main__":
    main()
