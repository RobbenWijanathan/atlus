"""Phase 6A restartable development replay. No reserved outcomes."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import argparse
import json
from pathlib import Path
import random
import time
from .phase5_mechanisms import REPORT, records
from .phase6_replay import OUT, sha, worker
from .r4p5_data import ROOT
from .experiment import binary


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False)
    if path.exists() and path.read_text() != raw:
        raise ValueError("Lock drift " + str(path))
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(raw)
        tmp.replace(path)


def manifest():
    banks = {}
    for row in records(REPORT, "r4_3f_inventory.csv"):
        if row["category"] != "train":
            continue
        f = Path(row["folder"])
        if (
            sha(f / "verified.json") != row["marker"]
            or sha(f / "cases.csv") != read(f / "verified.json")["files"]["cases.csv"]
        ):
            raise ValueError("Manifest drift")
        for x in records(f, "cases.csv"):
            k = x["key"]
            if k in banks:
                raise ValueError("Duplicated simulation")
            banks[k] = dict(
                path=str(f / (k + ".zip")),
                digest=x["archive"],
                load=int(x["offered"]),
                seed=int(x["seed"]),
                graph=x["graph"],
                real=False,
                width=float(x["km"]),
            )
    jobs = list(banks.values())
    index = {}
    for x in records(REPORT, "r4_3f_train_pairs.csv"):
        for side, col in [("parent", "original_cases"), ("child", "edited_cases")]:
            inputs = x[side]
            hashes = [banks[k]["digest"] for k in x[col].split("|")]
            if inputs in index:
                raise ValueError("Duplicated input")
            index[inputs] = hashes
    if (
        sorted(v for vs in index.values() for v in vs) != sorted(j["digest"] for j in jobs)
        or len(jobs) != 2640
    ):
        raise ValueError("Unmatched development cases")
    sets = read(ROOT / "eligibility_sensitivity.json")
    windows = sets["development"]["windows"]
    reserved = {c for role in ("calibration", "confirmation") for c, w in sets[role]["windows"]}
    for city, width in windows:
        if city in reserved or city not in {
            x["city"] for x in read(ROOT / "admission.json")["windows"]
        }:
            raise ValueError("Not development")
        f = ROOT.parent / "r4d" / city / width
        info = read(f / "record.json")
        for x in info["cases"]:
            jobs.append(
                dict(
                    path=str(f / x["file"]),
                    digest=x["sha"],
                    seed=x["seed"],
                    load=x["load"],
                    graph=info["graph"],
                    real=True,
                    width=float(width),
                    city=city,
                )
            )
    if len(jobs) != 2868 or len({x["digest"] for x in jobs}) != len(jobs):
        raise ValueError("Incomplete campaign")
    random.Random(61001).shuffle(jobs)
    return dict(jobs=jobs, index=index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (OUT / "banks").mkdir(parents=True, exist_ok=True)
    package = manifest()
    freeze(OUT / "manifest.json", package)
    files = [
        Path(__file__),
        Path(__file__).with_name("phase6_replay.py"),
        Path(__file__).with_name("r4_score.py"),
        Path(__file__).with_name("experiment.py"),
        REPORT / "r4_phase6a_protocol.md",
        binary("sumo"),
        OUT / "manifest.json",
        ROOT / "panel/index.json",
        ROOT / "eligibility_sensitivity.json",
    ]
    freeze(OUT / "lock.json", {str(p): sha(p) for p in files})
    jobs = package["jobs"]
    print("Locked", len(jobs), args.workers, flush=True)
    start = time.time()
    failures = {}
    with ProcessPoolExecutor(args.workers) as pool, (OUT / "events.jsonl").open("a") as log:
        futures = {pool.submit(worker, j): j for j in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            key = futures[fut]["digest"]
            try:
                k, h, r = fut.result()
                if key != k:
                    raise ValueError("Wrong key")
                event = dict(key=k, sha=h, seconds=r["seconds"])
            except Exception as e:
                failures[key] = repr(e)
                event = dict(key=key, error=repr(e))
                if len(failures) <= 5:
                    print("Quarantine", event, flush=True)
            print(json.dumps(dict(event, t=time.time())), file=log, flush=True)
            if n % 25 == 0 or n == len(jobs):
                print(n, len(failures), "quarantined", round(time.time() - start), "s", flush=True)
    (OUT / "errors.json").write_text(json.dumps(failures, indent=2))
    if failures:
        raise ValueError("Inspect quarantine")


if __name__ == "__main__":
    main()
