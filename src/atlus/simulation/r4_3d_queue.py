"""Resume Phase 3D from per-group evidence. Progress display is never authoritative."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import os
import time
from .r4_3d_run import ROOT, registry, location, complete, execute, dump
from .plan_inbound_v2 import read


def publish(path, record):
    # Windows can temporarily deny replacement while another process reads progress.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.pending")
    tmp.write_text(json.dumps(record, sort_keys=True, indent=1), encoding="utf8")
    for i in range(8):
        try:
            tmp.replace(path)
            return True
        except PermissionError:
            time.sleep(0.025 * 2**i)
    return False


def state(r):
    folder = location(r)
    if (folder / "review" / "verified.json").exists():
        folder = folder / "review"
    if not complete(r, folder):
        return None
    if (folder / "events.json").exists() or any(
        int(x["warnings"]) for x in read(folder / "cases.csv")
    ):
        return "review"
    return "verified"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rows = registry()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "progress-all.json"
    started = time.time()
    states = {}

    def progress(final=False):
        counts = dict(Counter(states.values()))
        record = dict(
            start=started,
            updated=time.time(),
            states=states,
            counts=counts,
            total=len(rows),
            pending=len(rows) - len(states),
            finished=final,
        )
        if not publish(path, record):
            print("Progress locked. Per-group checkpoints retained.", flush=True)
        if final or len(states) % 10 == 0:
            print(counts, flush=True)

    with ProcessPoolExecutor(args.workers) as pool:
        checks = {pool.submit(state, r): r for r in rows}
        missing = []
        for task in as_completed(checks):
            r = checks[task]
            status = task.result()
            if status:
                states[str(r["index"])] = status
            else:
                missing.append(r)
        if not args.check_only:
            progress()
            queue = {pool.submit(execute, r): r for r in missing}
            for task in as_completed(queue):
                r = queue[task]
                try:
                    task.result()
                    result = state(r)
                    if not result:
                        raise ValueError("Missing checkpoint")
                except Exception as exc:
                    result = "failed"
                    dump(location(r) / "failure.json", dict(error=repr(exc), row=r))
                    print(r["index"], repr(exc), flush=True)
                states[str(r["index"])] = result
                progress()
    ok = len(states) == len(rows) and "failed" not in states.values()
    progress(ok)
    if not ok:
        raise RuntimeError("Incomplete groups remain")


if __name__ == "__main__":
    main()
