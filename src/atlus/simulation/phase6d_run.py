"""Frozen, resumable paired replay with independent post-run QC, no learner fitting."""

import json
import random
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import phase6_replay as replay, phase6_verify as qc
from .phase6d_prepare import A, OUT, ARM, BASE, OLD, check, read, sha, freeze


def validate_plan():
    for p, v in read(OUT / "input_lock.json").items():
        check(sha(Path(p)) == v, "Drift " + p)
    districts = read(OUT / "manifest.json")
    rows = {r["key"]: r for r in read(A / "panel/index.json")["rows"] if r["real"]}
    check(
        len(districts) == len(rows) == 57 and set(rows) == {r["key"] for r in districts},
        "Population",
    )
    jobs = []
    for district in districts:
        row = rows[district["key"]]
        check((row["group"], row["width"]) == (district["city"], district["width"]), "Domain")
        index = {(j["arm"], j["seed"], j["load"]): j for j in district["jobs"]}
        fresh = {s for arm, s, n in index if arm == BASE}
        check(
            len(fresh) == 4 and len(index) == len(district["jobs"]) and not fresh.intersection(OLD),
            "Seeds",
        )
        expected = {(BASE, s, n) for s in fresh for n in [125, 2000]}
        if "excluded" not in district:
            expected.update((ARM, s, n) for s in [*fresh, *OLD] for n in [125, 2000])
        check(set(index) == expected, "Missing design cell")
        jobs.extend(district["jobs"])
    check(len({j["digest"] for j in jobs}) == len(jobs), "Duplicate run")
    check(len({j["seed"] for j in jobs if j["arm"] == BASE}) == 4 * 57, "Reused fresh seed")
    return jobs


def paired(job, source):
    with zipfile.ZipFile(job["path"]) as a, zipfile.ZipFile(source["path"]) as b:
        for name in ["drivers.xml", "ledger.csv"]:
            check(a.read(name) == b.read(name), "Unmatched input " + name)
        x, y = [json.loads(z.read("result.json")) for z in (a, b)]
        for k in ["seed", "driver", "graph", "controls", "offered", "horizon", "arguments"]:
            check(x[k] == y[k], "Mismatched " + k)


def process(job, reference):
    replay.OUT = qc.OUT = OUT
    if reference:
        check(sha(Path(reference["path"])) == reference["digest"], "Changed paired source")
        paired(job, reference)
    k, h, _ = replay.worker(job)
    result = qc.validate(job, dict(key=k, sha=h))
    return {
        name: result[name]
        for name in (
            "sha",
            "points",
            "completion",
            "seed",
            "load",
            "state",
            "extra",
            "active",
            "waiting",
            "halted",
            "error",
            "seconds",
            "cut",
            "end",
            "counts",
        )
    }


def run():
    jobs = validate_plan()
    (OUT / "banks").mkdir(exist_ok=True)
    freeze(
        OUT / "run_lock.json",
        {str(p): sha(p) for p in [OUT / "manifest.json", OUT / "input_lock.json", Path(__file__)]},
    )
    references = {(j["key"], j["seed"], j["load"]): j for j in jobs if j["arm"] == BASE}
    old = {j["digest"]: j for j in read(A / "manifest.json")["jobs"] if j["real"]}
    for r in read(A / "panel/index.json")["rows"]:
        if r["real"]:
            for load in r["bank_ids"]:
                for h in load:
                    j = old[h]
                    references[r["key"], j["seed"], j["load"]] = j
    random.Random(64071).shuffle(jobs)
    start = time.time()
    good = {}
    bad = {}
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(8) as pool, (OUT / "events.jsonl").open("a") as log:
        pending = {
            pool.submit(
                process, j, references[j["key"], j["seed"], j["load"]] if j["arm"] == ARM else None
            ): j
            for j in jobs
        }
        for i, future in enumerate(as_completed(pending), 1):
            j = pending[future]
            h = j["digest"]
            try:
                record = future.result()
                good[h] = record
                event = dict(h=h, sha=record["sha"])
            except Exception as ex:
                bad[h] = repr(ex)
                event = dict(h=h, exception=repr(ex))
                if len(bad) <= 4:
                    print("Quarantine", h, repr(ex)[:300], flush=True)
            print(json.dumps(dict(time=time.time(), **event)), file=log, flush=True)
            if i % 25 == 0 or i == len(jobs):
                print(
                    i,
                    "of",
                    len(jobs),
                    len(bad),
                    "failed",
                    round(time.time() - start),
                    "seconds",
                    flush=True,
                )
            if i == 12 and len(bad) >= 10:
                for pending_job in pending:
                    pending_job.cancel()
                raise RuntimeError("Systematic failure")
    freeze(OUT / "verified.json", dict(good=good, errors=bad, lock=sha(OUT / "run_lock.json")))
    print(sha(OUT / "verified.json"), flush=True)


if __name__ == "__main__":
    run()
