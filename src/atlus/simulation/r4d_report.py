"""Reconcile every development window, including failures, before publishing transfer errors."""

import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from .r4d_transfer import ROOT, REPORT, sha, WIDTHS, SEEDS, LOADS
from .r4d_score import summary


def network_digest(raw):
    # Ignore netconvert's timestamp and file paths in the prolog only.
    start = raw.index(b"<net ")
    return hashlib.sha256(raw[start:]).hexdigest()


def categories(log):
    flags = set()
    for s in log.decode().splitlines():
        if not s.startswith("Warning:") or " total messages " in s:
            continue
        flags.add(
            next(
                (
                    key
                    for prefix, key in [
                        ("Found sharp turn", "sharp"),
                        ("Found angle", "angle"),
                        ("Speed of", "turn_speed"),
                        ("Ambiguity in turnarounds", "uturn"),
                        ("Intersecting left turns", "left_conflict"),
                        ("Shape for junction", "junction_shape"),
                    ]
                    if s.startswith("Warning: " + prefix)
                ),
                "other",
            )
        )
    return flags


def main():
    transfer = json.loads((ROOT / "transfer.json").read_bytes())
    if transfer["pending"]:
        raise ValueError("Transfer still running")
    meta = json.loads((ROOT / "protocol.json").read_bytes())
    if sha(ROOT / "sources.json") != meta["sources"]:
        raise ValueError("Changed cohort")
    for name, value in json.loads((ROOT / "model-lock.json").read_bytes()).items():
        if sha(Path(name)) != value:
            raise ValueError("Changed estimator")
    rows, records, flags = [], [], Counter()
    for city in json.loads((ROOT / "sources.json").read_bytes()):
        if city["exclude"]:
            continue
        for km in WIDTHS:
            folder = ROOT / city["city"] / str(km)
            info = dict(city=city["city"], km=km)
            if not (folder / "scores.json").exists():
                error = json.loads((folder / "error.json").read_bytes())
                if error["error"] != transfer["excluded"][folder.as_posix()]:
                    raise ValueError("Missing exclusion")
                rows.append(
                    dict(
                        **info,
                        status=error["error"],
                        arcs=error.get("arcs"),
                        retained=error.get("retained"),
                    )
                )
                continue
            r = json.loads((folder / "scores.json").read_bytes())
            rec = json.loads((folder / "record.json").read_bytes())
            if (
                sha(folder / "record.json") != r["source"]
                or r["city"] != city["city"]
                or r["km"] != km
                or sha(ROOT / "model-lock.json") != r["model_lock"]
            ):
                raise ValueError("Wrong owner")
            cases = rec["cases"]
            if len(cases) != len(LOADS) * len(SEEDS):
                raise ValueError("Incomplete district")
            seen, network = set(), set()
            for case in cases:
                path = folder / case["file"]
                if sha(path) != case["sha"]:
                    raise ValueError("Changed simulation")
                with zipfile.ZipFile(path) as z:
                    seen.update(categories(z.read("netconvert.log")))
                    network.add(network_digest(z.read("base.net.xml")))
            if len(network) != 1:
                raise ValueError("Network changed across loads or seeds")
            flags.update(seen)
            records.append(r)
            flat = dict(
                **info,
                arcs=r["arcs"],
                retained=r["retained"],
                status="runtime review"
                if r["runtime"]
                else "conversion review"
                if seen
                else "clean",
                flags="|".join(sorted(seen)),
            )
            for j, load in enumerate(LOADS):
                for method, array in dict(actual=r["actual"], **r["predictions"]).items():
                    flat[f"{method}_{load}_service"], flat[f"{method}_{load}_completion"] = array[j]
            rows.append(flat)
    regular = [r for r in records if not r["runtime"]]
    if (
        len(rows) != transfer["planned"]
        or len(records) + len(transfer["excluded"]) != len(rows)
        or summary(regular) != transfer["no_runtime_warnings"]
    ):
        raise ValueError("Aggregate drift")
    with (REPORT / "r4d_windows.csv").open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader()
        w.writerows(rows)
    result = dict(
        status=dict(Counter(r["status"] for r in rows)),
        warning_windows=dict(flags),
        sumo_cases=len(records) * len(LOADS) * len(SEEDS),
        cities=len(set(r["city"] for r in records)),
        retained_length_quantiles=np.percentile(
            [r["retained"] for r in records], [0, 25, 50, 75, 100]
        ).tolist(),
        median_absolute_bank_gap=np.median(
            [r["bank_difference"] for r in records], axis=0
        ).tolist(),
    )
    (REPORT / "r4d_integrity.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
