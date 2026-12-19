"""Fail-closed development release and CPU replay, never trains or opens holdouts."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import time
import zipfile

import numpy as np
from .phase6_campaign import OUT, ROOT, sha, read, freeze
from .phase6_verify import validate
from .phase6_split import split, targets
from .r4p5_data import Panel, decode, encode


def check_lock():
    for file in ("lock.json", "extension_lock.json"):
        for path, expected in read(OUT / file).items():
            if sha(Path(path)) != expected:
                raise ValueError("Locked input changed " + path)


def read_events():
    events = {}
    for name in ("events", "extra"):
        path = OUT / (name + ".jsonl")
        if path.exists():
            for line in path.read_text().splitlines(keepends=True):
                if line.endswith("\n"):
                    event = json.loads(line)
                    events[event["key"]] = event
    return events


def combine(manifest, extension):
    jobs = {j["digest"]: j for j in manifest["jobs"] + extension["jobs"]}
    if len(jobs) != 3300:
        raise ValueError("Incomplete manifest")
    index = {k: v[:] for k, v in manifest["index"].items()}
    for j in extension["jobs"]:
        src = jobs[j["parent_source"]]
        if src["graph"] != j["graph"] or src["seed"] != j["seed"] or src["load"] != 2000:
            raise ValueError("Unmatched extension")
        index[j["input"]].append(j["digest"])
    return jobs, index


def assemble(jobs, index, extension, audit, results, excluded=None):
    from .phase6_quarantine import owners

    excluded = excluded or {}
    assignment = owners(jobs, index, extension["high"])
    kept = {k for k, g in assignment.items() if g not in excluded}
    if not kept.issubset(results) or set(results) - set(jobs):
        raise ValueError("Partial or unrelated simulation results")
    rows = []
    ids = Counter()
    allowed = (
        "key",
        "group",
        "real",
        "profile",
        "pair",
        "side",
        "width",
        "work",
        "rule",
        "rate",
        "family",
        "edit",
        "weight",
    )
    for old in read(ROOT / "panel/index.json")["rows"]:
        if old["real"] or old["group"] in excluded:
            continue
        row = {k: old[k] for k in allowed}
        key = row["key"]
        keys = ([extension["high"][key]] if row["profile"] else []) + [key]
        banks = [[results[x] for x in index[k]] for k in keys]
        if len({jobs[v["digest"]]["graph"] for a in banks for v in a}) != 1:
            raise ValueError("Wrong paired geometry")
        rows.append(targets(row, banks))
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if (a["side"], b["side"]) != (0, 1) or any(
            a[k] != b[k]
            for k in ("pair", "group", "seeds", "profile", "rate", "rule", "work", "width")
        ):
            raise ValueError("Split modification")
    files = {r["key"]: audit["files"][r["key"]] for r in rows}
    windows = [r for r in audit["real"] if r["role"] == "development" and r["city"] not in excluded]
    sizes = Counter(x["city"] for x in windows)
    real = defaultdict(list)
    for h, x in jobs.items():
        if x["real"] and h in kept:
            real[x["city"], x["width"], x["graph"], x["load"]].append(results[h])
    for x in windows:
        k, g, w = x["key"], x["city"], float(x["width"])
        files[k] = x["file"]
        row = dict(
            key=k,
            group=g,
            real=True,
            profile=True,
            pair=None,
            side=None,
            width=w,
            work="inbound",
            rule="PFA",
            rate=2000,
            family="street",
            edit=None,
            weight=1 / sizes[g],
        )
        rows.append(targets(row, [real[g, w, x["graph"], load] for load in (125, 2000)]))
    for row in rows:
        for hashes in row["bank_ids"]:
            ids.update(hashes)
    if (
        ids != Counter(kept)
        or len({r["group"] for r in rows}) + len(excluded) != 210
        or {r["key"] for r in rows} != set(files)
    ):
        raise ValueError("Release incomplete")
    folds = split(rows)
    return dict(
        rows=rows, files=files, mixed=True, benchmark="6A-v1", folds=folds, excluded=excluded
    )


def package(panel, results):
    for path in (
        "lock.json",
        "extension_lock.json",
        "audit.json",
        "manifest.json",
        "supplement.json",
    ):
        panel[path] = sha(OUT / path)
    if read(OUT / "audit.json")["source"] != sha(Path(__file__).with_name("phase6_audit.py")):
        raise ValueError("Changed audit")
    panel["code"] = {
        n: sha(Path(__file__).with_name("phase6_" + n + ".py"))
        for n in ("split", "publish", "verify", "quarantine")
    }
    freeze(OUT / "verified.json", results)
    panel["verified"] = sha(OUT / "verified.json")
    freeze(OUT / "panel/index.json", panel)
    p = Panel(OUT / "panel")
    for fold in range(4):
        fit, stop, assessment = p.split(fold)
        weights = p.weights(fit, True)
        if not np.isclose(weights[p.real[fit]].sum(), 0.5) or not np.isclose(weights.sum(), 1):
            raise ValueError("Domain weighting")
        if fold and (p.score(stop, p.y[stop]) > 1e-8 or not len(assessment)):
            raise ValueError("Stopping alignment")
    for tier in "AB":
        np.testing.assert_allclose(
            decode(encode(p.y, p.b[tier]), p.b[tier], p.profile), p.y, atol=1e-7
        )
    dest = OUT / "development.zip"
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        for path in [OUT / "panel/index.json", *p.paths, OUT / "verified.json", OUT / "audit.json"]:
            z.writestr(zipfile.ZipInfo(path.relative_to(OUT).as_posix()), path.read_bytes())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(p.paths) + 3:
            raise ValueError("Bad package")
    tmp.replace(dest)
    summary = {}
    for domain, real in [("synthetic", False), ("real", True)]:
        rows = [r for r in p.rows if r["real"] == real and r["profile"]]
        summary[domain] = dict(
            profiles=len(rows),
            groups=len({r["group"] for r in rows}),
            severe=sum(r["severe"] for r in rows),
            standstill=sum(r["standstill"] for r in rows),
            disagreement=sum(r["disagreement"] for r in rows),
        )
    freeze(
        OUT / "release.json",
        dict(
            signature=p.signature,
            archive=sha(dest),
            n=p.n,
            states=Counter(v["state"] for v in results.values()),
            coverage=summary,
            folds=panel["folds"],
        ),
    )
    print("Release verified", p.signature, summary, flush=True)


def main(watch):
    while not (OUT / "supplement.json").exists():
        if not watch:
            raise ValueError("Supplement pending")
        time.sleep(30)
    check_lock()
    base, extra = read(OUT / "manifest.json"), read(OUT / "supplement.json")
    jobs, index = combine(base, extra)
    results = {}
    while True:
        events = read_events()
        if set(events) - set(jobs):
            raise ValueError("Unknown bank")
        failed = {k: v for k, v in events.items() if "error" in v}
        for key, event in events.items():
            if key not in failed and key not in results:
                results[key] = validate(jobs[key], event)
        progress = dict(
            verified=len(results),
            expected=len(jobs),
            errors=len(failed),
            audit=(OUT / "audit.json").exists(),
            updated=time.time(),
        )
        tmp = OUT / "release_progress.tmp"
        tmp.write_text(json.dumps(progress))
        tmp.replace(OUT / "release_progress.json")
        print(progress, flush=True)
        if len(results) + len(failed) == len(jobs) and progress["audit"]:
            break
        if not watch:
            raise ValueError("Partial release")
        time.sleep(45)
    check_lock()
    for key, res in results.items():
        if sha(OUT / "banks" / (key + ".zip")) != res["sha"]:
            raise ValueError("Changed bank")
    excluded = {}
    if failed:
        from .phase6_quarantine import reproduce, owners

        reproduce(jobs, failed)
        by = owners(jobs, index, extra["high"])
        for key, event in failed.items():
            excluded.setdefault(by[key], {})[key] = event["error"]
        dropped = {k: g for k, g in by.items() if g in excluded}
        freeze(OUT / "quarantine.json", dict(excluded=excluded, dropped=dropped))
        results = {k: v for k, v in results.items() if k not in dropped}
    panel = assemble(jobs, index, extra, read(OUT / "audit.json"), results, excluded)
    package(panel, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    main(parser.parse_args().watch)
