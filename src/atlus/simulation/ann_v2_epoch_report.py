"""Validate and summarize the filtered Colab epoch benchmark records."""

import json
from pathlib import Path
import math
from statistics import median

from .geometry import table, REPORT
from .ann_v2_bundle import sha

ROOT = Path("dataset/outputs/colab-v2/epoch_01")


def summarize(events, cohort):
    if not events or events[0]["tag"] != "device" or events[-1] != {"tag": "done", "models": 10}:
        raise ValueError("Incomplete run")
    device = events[0]
    maps = cohort["rows"]
    if (
        not device["cuda"]
        or device["maps"] != len(maps)
        or device["groups"] != len({r["group"] for r in maps})
        or device["excluded"] != cohort["excluded"]
        or any(r["role"] != "development" or r["fold"] == 1 for r in maps)
    ):
        raise ValueError("Unexpected benchmark cohort")
    keys = (
        "dense",
        "sets",
        "junction",
        "road",
        "route",
        "aux",
        "aggregate",
        "road_geometry",
        "sets_geometry",
        "shuffled",
    )
    checks, times = {}, {}
    for e in events[1:-1]:
        kind = e["model"]
        if kind not in keys:
            raise ValueError("Unknown model")
        if e["tag"] == "equality":
            key = kind, e["roads"]
            if key in checks or any(not math.isfinite(e[k]) or e[k] < 0 for k in device["limits"]):
                raise ValueError("Duplicate or invalid equality record")
            if e["passed"] != all(e[k] <= t for k, t in device["limits"].items()):
                raise ValueError("Equality mismatch")
            checks[key] = e
        elif e["tag"] == "epochs":
            key = kind, e["fast"]
            if (
                key in times
                or len(e["seconds"]) != 3
                or any(
                    not math.isfinite(v) or v <= 0
                    for v in [*e["seconds"], e["first"], e["peak_mib"]]
                )
            ):
                raise ValueError("Duplicate or invalid timing")
            times[key] = e
        else:
            raise ValueError("Unexpected event")
    result = []
    for k in keys:
        tests = [v for (kind, _), v in checks.items() if kind == k]
        if len(tests) != 2 or (k, False) not in times or (k, True) not in times:
            raise ValueError("Missing model observations")
        old, new = times[k, False], times[k, True]
        a, b = median(old["seconds"]), median(new["seconds"])
        result.append(
            dict(
                model=k,
                equivalent=all(t["passed"] for t in tests),
                serial_s=a,
                cached_s=b,
                speedup=a / b,
                serial_first_s=old["first"],
                cached_first_s=new["first"],
                serial_peak_mib=old["peak_mib"],
                cached_peak_mib=new["peak_mib"],
                builds=new["builds"],
                **{key: max(t[key] for t in tests) for key in device["limits"]},
            )
        )
    return result


if __name__ == "__main__":
    events = []
    for line in (ROOT / "results.log").read_text(encoding="utf-8-sig").splitlines():
        if "V2BENCH " in line:
            events.append(json.loads(line.split("V2BENCH ", 1)[1]))
    cohort = json.loads((ROOT / "cohort.json").read_bytes())
    rows = summarize(events, cohort)
    import zipfile, hashlib

    with zipfile.ZipFile(ROOT / "epoch.zip") as archive:
        manifest = archive.read("data/manifest.json")
        if (
            json.loads(manifest) != cohort
            or events[0]["manifest"] != hashlib.sha256(manifest).hexdigest()
            or sha(ROOT / "epoch.zip") not in (ROOT / "transfer/remote.py").read_text()
        ):
            raise ValueError("Changed benchmark archive")
    table(REPORT / "ann_v2_epoch.csv", rows)
    print(sum(r["equivalent"] for r in rows), "of", len(rows), "passed tolerance checks")
