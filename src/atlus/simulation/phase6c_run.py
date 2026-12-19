"""Restartable holdout replay. Verify requests and receipts without joining scores."""

import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from . import phase6_replay as replay, phase6_supplement as extra, phase6_verify as qc
from .phase6c_manifest import OUT, read, freeze, verify, sha, require, SIDES
from .phase6_campaign import REPORT

PRED = "3dcecc3d6d27bce364dd076575a9e53b78aede2ca0a5e0ba6076c42358ce2c96"


def pins():
    require(sha(OUT / "predictions.json") == PRED, "Prediction drift")
    for lock in (
        OUT / "predictions.sha256.json",
        OUT / "prediction_lock.json",
        replay.OUT / "extension_lock.json",
        replay.OUT / "lock.json",
    ):
        for name, h in read(lock).items():
            require(sha(Path(name)) == h, "Changed file " + name)


def task(item):
    # Each subprocess owns an isolated output namespace for the original kernels.
    replay.OUT = qc.OUT = extra.OUT = OUT
    job = item
    if item.get("prefix"):
        job = extra.prefix((item["group"] + "-" + item["role"], item))
    key = job["digest"]
    path = Path(job["path"])
    require(sha(path) == key, "Source archive")
    with zipfile.ZipFile(path) as z:
        spec = json.loads(z.read("result.json"))
        require(
            spec["controls"] == job["controls"]
            and spec["workload"] == "inbound"
            and float(spec["km"]) == job["width"],
            "Policy drift",
        )
        rows = csv.DictReader(io.StringIO(z.read("ledger.csv").decode()))
        fields = ("id", "stratum", "distance", "scheduled", "speed_factor", "x0", "y0", "x1", "y1")
        requests = [[r[k] for k in fields] for r in rows]
    require(len(requests) == job["load"], "Request count")
    k, h, _ = replay.worker(job)
    event = dict(key=k, sha=h)
    qc.validate(job, event)
    for n in (125, job["load"]):
        event[str(n)] = hashlib.sha256(json.dumps(requests[:n]).encode()).hexdigest()
    return dict(job=job, event=event)


def index(receipts, groups):
    by = {}
    for r in receipts:
        j, e = r["job"], r["event"]
        key = (j["group"], j["role"], j["load"], j["seed"])
        require(key not in by and j["digest"] == e["key"], "Duplicate")
        by[key] = e
    require(len(by) == len({x["key"] for x in by.values()}) == 800, "Incomplete reserve")
    for g, row in groups.items():
        for s in row["parent"]["2000"]:
            low = [by[g, side, 125, s]["125"] for side in SIDES]
            high = [by[g, side, 2000, s] for side in SIDES]
            require(
                len(set(low + [h["125"] for h in high])) == 1
                and high[0]["2000"] == high[1]["2000"],
                "Demand mismatch " + g,
            )
    return by


def run():
    verify()
    pins()
    for name in ("prefix", "banks"):
        (OUT / name).mkdir(exist_ok=True)
    package = read(OUT / "manifest.json")
    jobs = package["jobs"]
    groups = package["groups"]
    tasks = jobs + [
        dict(j, prefix=True)
        for j in jobs
        if j["load"] == 2000 and j["seed"] not in groups[j["group"]][j["role"]]["125"]
    ]
    require(len(tasks) == 800, "Extension")
    freeze(
        OUT / "run_lock.json",
        {
            str(p): sha(p)
            for p in [
                Path(__file__),
                Path(qc.__file__),
                REPORT / "r4_phase6c_protocol.md",
                OUT / "predictions.sha256.json",
                OUT / "manifest.json",
            ]
        },
    )
    tasks.sort(key=lambda j: (bool(j.get("prefix")), j["load"], -j["width"]))
    results = []
    errors = []
    start = time.time()
    with ProcessPoolExecutor(8) as pool, (OUT / "events.jsonl").open("a") as log:
        pending = {pool.submit(task, j): j for j in tasks}
        for n, future in enumerate(as_completed(pending), 1):
            try:
                r = future.result()
                results.append(r)
                event = dict(receipt=r)
            except Exception as ex:
                event = dict(job=pending[future], error=repr(ex))
                errors.append(event)
                if len(errors) <= 3:
                    print("QC failure", event, flush=True)
            print(json.dumps(dict(t=time.time(), **event)), file=log, flush=True)
            if n % 20 == 0:
                print(n, len(errors), "failed", round(time.time() - start), "seconds", flush=True)
            if len(errors) >= 8 and n <= 12:
                for x in pending:
                    x.cancel()
                raise RuntimeError("Systematic failure")
    (OUT / "errors.json").write_text(json.dumps(errors))
    require(not errors, "Quarantine. No partial evaluation.")
    index(results, groups)
    freeze(OUT / "verified.json", sorted(results, key=lambda r: r["event"]["key"]))
    print("Verified", sha(OUT / "verified.json"), flush=True)


if __name__ == "__main__":
    run()
