"""Validate the result stream from the isolated Colab profiling session."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re

from .geometry import REPORT, table

ROOT = Path("dataset/outputs/colab-v2/profile")
MODELS = (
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


def parse(log, script):
    source = script.read_bytes()
    payload = base64.b64decode(
        re.search(rb"payload=base64.b64decode\(b'([^']+)'\)", source)[1], validate=True
    )
    expected = hashlib.sha256(payload).hexdigest()
    entries = []
    for line in log.splitlines():
        match = re.search(r"\b(AT_DEVICE|AT_PROFILE|AT_OOM|AT_DONE)\s+(\{.*\})", line)
        if match:
            entries.append((match[1], json.loads(match[2])))
    if not entries or entries[0][0] != "AT_DEVICE" or entries[-1][0] != "AT_DONE":
        raise ValueError("Incomplete job")
    device = entries[0][1]
    if device["checksum"] != expected or not device["cuda"] or not device["gpu"]:
        raise ValueError("Unexpected device or payload")
    pending = {(k, s) for k in MODELS for s in ("median", "largest")}
    if len(pending) != entries[-1][1]["expected"]:
        raise ValueError("Unexpected job size")
    rows = []
    for tag, data in entries[1:-1]:
        key = data["model"], data["sample"]
        if tag not in ("AT_OOM", "AT_PROFILE") or key not in pending:
            raise ValueError("Unknown or repeated trial")
        pending.remove(key)
        row = dict(
            model=key[0],
            sample=key[1],
            status=tag,
            parameters="",
            peak_mib="",
            prep_ms="",
            forward_ms="",
            backward_ms="",
            update_ms="",
            total_ms="",
            total_p90_ms="",
            inference_ms="",
        )
        if tag == "AT_PROFILE":
            expected_shape = (2136, 64968) if key[1] == "median" else (5409, 57695)
            if (data["roads"], data["visits"]) != expected_shape:
                raise ValueError("Unexpected sample")
            times = data["prep_forward_backward_update_total_ms"]
            if (
                len(times) != 5
                or any(
                    not math.isfinite(v) or v < 0
                    for v in (*times, data["total_p90_ms"], data["inference_ms"], data["peak_mib"])
                )
                or data["peak_mib"] > device["memory_mib"]
                or data["total_p90_ms"] < times[-1]
            ):
                raise ValueError("Invalid performance counters")
            row.update(
                zip(("prep_ms", "forward_ms", "backward_ms", "update_ms", "total_ms"), times)
            )
            for k in ("parameters", "peak_mib", "inference_ms", "total_p90_ms"):
                row[k] = data[k]
        rows.append(row)
    if pending:
        raise ValueError("Missing profiles")
    return device, rows


if __name__ == "__main__":
    device, rows = parse(
        (ROOT / "results.log").read_text(encoding="utf-8-sig"), ROOT / "transfer/profile.py"
    )
    table(REPORT / "ann_v2_colab_profile.csv", rows)
    (REPORT / "ann_v2_colab_device.json").write_text(json.dumps(device, indent=2))
    print(device, len(rows), "records")
