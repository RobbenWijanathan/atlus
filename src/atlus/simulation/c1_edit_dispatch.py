"""Low-memory serial front end to the frozen paired intervention queue."""

import ctypes
import time
from pathlib import Path
from . import c1_interventions as edits


def memory():
    stat = (ctypes.c_ulonglong * 8)()
    stat[0] = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(stat):
        raise OSError("Memory status")
    return stat[2] / 1e9, stat[4] / 1e9


def serial():
    import msvcrt

    out = edits.OUT
    with (out / "queue.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        cohort = edits.read(out / "cohort.json")
        if edits.lock_id() != cohort["lock"] or edits.d.sha(Path(edits.__file__)) != cohort["code"]:
            raise ValueError("Frozen cohort changed")
        flag = out / "PAUSE"
        if flag.exists() and flag.read_text().startswith("Switch idle road edit queue"):
            flag.rename(out / "dispatch-change.txt")
        file = out / "status.json"
        progress = edits.read(file) if file.exists() else {}
        rows = [
            (edits.read(edits.paths(r)[0])["arcs"], r)
            for r in cohort["rows"]
            if r["kind"] == "crop"
        ]
        # Single in-process worker, no process pool until there is room to run in parallel.
        for size, r in sorted(rows, key=lambda x: x[0]):
            if size > 8000:
                break
            for op in ("close", "add"):
                key = r["id"] + "-" + op
                if progress.get(key) == "complete":
                    continue
                while True:
                    if flag.exists() or time.time() >= edits.FREEZE:
                        return False
                    ram, commit = memory()
                    if ram > 4.5 and commit > 5:
                        return True
                    if ram > 0.55 + size * 0.00015 and commit > 1.25 + size * 0.0002:
                        break
                    time.sleep(10)
                print("serial", key, round(ram, 2), round(commit, 2), flush=True)
                try:
                    progress[key] = edits.run_edit(r, op, cohort["lock"])
                except Exception as exc:
                    progress[key] = "held: " + repr(exc)
                edits.save(file, progress)
                print(key, progress[key], flush=True)
        return True


def parallel():
    """Take over only at an archived trial boundary, with one writer per parent."""
    import msvcrt
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

    out = edits.OUT
    flag = out / "PAUSE"
    with (out / "queue.lock").open("a+b") as lock:
        while time.time() < edits.FREEZE:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(15)
        else:
            return
        cohort = edits.read(out / "cohort.json")
        if edits.lock_id() != cohort["lock"] or edits.d.sha(Path(edits.__file__)) != cohort["code"]:
            raise ValueError("Frozen experiment changed")
        if flag.exists() and flag.read_text().startswith("Switch from constrained dispatch"):
            flag.rename(out / "parallel-change.txt")
        file = out / "status.json"
        progress = {k: v for k, v in edits.read(file).items() if v != "pending"}
        edits.save(file, progress)
        rows = sorted(cohort["rows"], key=lambda r: r["kind"] != "full")
        pending = [
            (r, op) for op in ("close", "add") for r in rows if r["id"] + "-" + op not in progress
        ]
        active = {}
        with ProcessPoolExecutor(4) as pool:
            while pending or active:
                if time.time() >= edits.FREEZE or flag.exists():
                    pending.clear()
                ram, commit = memory()
                for r, op in pending.copy():
                    if len(active) >= 4:
                        break
                    if any(r["id"] == k for k, _ in active.values()):
                        continue
                    cost = 2.0 if r["kind"] == "full" else 1.1
                    if ram < 3 + cost or commit < 5 + cost:
                        continue
                    pending.remove((r, op))
                    key = r["id"] + "-" + op
                    active[pool.submit(edits.run_edit, r, op, cohort["lock"])] = (r["id"], op)
                    print("started", key, flush=True)
                    ram -= cost
                    commit -= cost
                if not active:
                    if pending:
                        time.sleep(15)
                    continue
                done, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for f in done:
                    key = "-".join(active.pop(f))
                    try:
                        progress[key] = f.result()
                    except Exception as exc:
                        progress[key] = "held: " + repr(exc)
                    edits.save(file, progress)
                    print(key, progress[key], flush=True)


if __name__ == "__main__":
    import sys

    if "--parallel" in sys.argv:
        parallel()
    elif serial():
        edits.main()
