"""CPU-only progress checkpoints behind the active SUMO jobs. Run from project root."""

from pathlib import Path
from datetime import datetime
import ctypes
import json
import subprocess
import sys
import time

OUT = Path("dataset/outputs/c1/interventions")


def available():
    a = (ctypes.c_ulonglong * 8)()
    a[0] = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(a):
        raise OSError("Memory status")
    return a[2] / 1e9 >= 2.5 and a[4] / 1e9 >= 4.0


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def main():
    import msvcrt

    with (OUT / "assessment.lock").open("a+b") as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        total = len(read(OUT / "cohort.json")["rows"]) * 2
        deadline = read(OUT.parent / "progress.json")["deadline"]
        errors = 0
        while True:
            status = read(OUT / "status.json")
            last = read(OUT / "validation.json").get("progress", {})
            complete = sum(k not in last and v == "complete" for k, v in status.items())
            done = len(status) == total or time.time() > deadline + 1900
            city = any("-full-" in k and k not in last for k in status)
            if status != last and (complete >= 4 or city or done) and available():
                try:
                    for script in ("c1_validation", "c1_validation_report"):
                        subprocess.run(
                            [sys.executable, "-u", "-m", "atlus.simulation." + script], check=True
                        )
                    print(datetime.now(), len(status), "/", total, flush=True)
                    errors = 0
                except subprocess.CalledProcessError:
                    errors += 1
                    if errors >= 3:
                        raise
                    time.sleep(90)
                continue
            if done and status == last:
                break
            if time.time() > deadline + 3600:
                raise TimeoutError("Pending validation after cutoff")
            time.sleep(30)


if __name__ == "__main__":
    main()
