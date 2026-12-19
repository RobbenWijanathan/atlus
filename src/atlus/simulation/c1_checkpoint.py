"""Seal a reproducible training/validation snapshot without reading reserve outcomes."""

import argparse
import csv
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from .c1_plan import check, SPLITS
from .c1_graphs import ROOT, paths, d, save
from .c1_queue import RUNS, ORDER, lock_id, V1, verify_v1, FREEZE
from .c1_simulate import trial, load


def table(file, rows, fields):
    with file.open("w", encoding="utf8", newline="") as f:
        write = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        write.writeheader()
        write.writerows(rows)


def verify_record(r, meta, i, lock, deep):
    path = RUNS / r["id"] / f"{i}.json"
    if not path.exists():
        return None
    v = json.loads(path.read_bytes())
    spec = dict(trial(r, i), lock=V1 if v["lock"] == V1 else lock, graph=meta["graph"])
    if (
        any(v.get(k) != a for k, a in spec.items())
        or v["audit"]["arc_count"] != meta["arcs"]
        or v["warnings"]
        or not 0 <= v["points"] <= 100
        or not 0 <= v["completion"] <= 100
        or sum(v["counts"].values()) != v["offered"]
    ):
        raise ValueError("Unverified trial " + str(path))
    if deep:
        archive = path.with_suffix(".zip")
        if d.sha(archive) != v["sha"] or load(archive, spec) != {
            k: a for k, a in v.items() if k != "sha"
        }:
            raise ValueError("Archive mismatch " + str(path))
    return v


def paired(r, records):
    levels = defaultdict(dict)
    for rec in records:
        levels[rec["level"]][rec["repeat"]] = rec
    if not all(len(levels[i]) == 2 for i in (0, 4)):
        return []
    rows = []
    for i, reps in sorted(levels.items()):
        if len(reps) != 2:
            continue
        a, b = reps[0], reps[1]
        if a["seed"] == b["seed"] or a["offered"] != b["offered"]:
            raise ValueError("Pairing drift")
        rows.append(
            dict(
                id=r["id"],
                level=i,
                offered=a["offered"],
                score=(a["points"] + b["points"]) / 2,
                completion=(a["completion"] + b["completion"]) / 2,
                score_se=abs(a["points"] - b["points"]) / 2,
                stall_fraction=sum(v["state"] == "standstill" for v in (a, b)) / 2,
                first=a["sha"],
                second=b["sha"],
            )
        )
    return rows


def report(export=False):
    start = time.time()
    rows = json.loads((ROOT / "plan.json").read_bytes())
    check(rows)
    lock = lock_id()
    if (ROOT / "v1_lock.json").exists():
        verify_v1()
    if lock != json.loads((ROOT / "label_lock.json").read_bytes())["lock"]:
        raise ValueError("Frozen release drift")
    matrix, labels, inputs, seen = [], [], [], {}
    errors = Counter()
    costs = defaultdict(list)
    for r in rows:
        k = r["id"]
        item = {
            a: r[a]
            for a in ("id", "group", "split", "kind", "band", "km", "area", "pattern", "policy")
        }
        item.update(state="pending_graph", runs=0)
        matrix.append(item)
        path, file = paths(r)
        if not path.exists():
            continue
        meta = json.loads(path.read_bytes())
        if meta["row"] != r:
            raise ValueError("Changed drawing " + k)
        if not meta["ok"]:
            errors[meta["error"]] += 1
            item.update(state="graph_hold", reason=meta["error"])
            continue
        if seen.setdefault(meta["graph"], k) != k:
            raise ValueError("Duplicate graph " + k)
        item.update(graph=meta["graph"], arcs=meta["arcs"], nodes=meta["nodes"], sha=meta["sha"])
        if r["split"] not in ("train", "validation"):
            if (RUNS / k).exists():
                raise ValueError("Reserve dispatch " + k)
            item["state"] = "sealed"
            continue
        error = RUNS / k / "error.json"
        if error.exists():
            msg = json.loads(error.read_bytes())["error"]
            item.update(state="simulation_hold", reason=msg)
            errors[msg] += 1
            continue
        records = []
        for i in range(len(ORDER)):
            rec = verify_record(r, meta, i, lock, export)
            if rec is None:
                break
            records.append(rec)
            costs[r["kind"]].append(rec["elapsed"])
        item.update(runs=len(records), state="collecting")
        usable = paired(r, records)
        if usable:
            if export and d.sha(file) != meta["sha"]:
                raise ValueError("Cache mismatch " + k)
            item["state"] = "curve" if len(usable) == 5 else "paired"
            inputs.append(dict(item, path=file.as_posix()))
            labels.extend(usable)
    ready = Counter(x["split"] + "_" + x["kind"] for x in inputs)
    bands = {
        s: sorted({x["band"] for x in inputs if x["split"] == s and x["kind"] == "synthetic"})
        for s in ("train", "validation")
    }
    progress = (
        json.loads((ROOT / "progress.json").read_bytes())
        if (ROOT / "progress.json").exists()
        else {}
    )
    counts = Counter(x["state"] for x in matrix)
    stats = dict(
        lock=lock,
        created=start,
        states=dict(counts),
        paired_by_source=dict(ready),
        ready_bands=bands,
        covered_runs=sum(x["runs"] for x in matrix),
        planned_runs=sum(r["split"] in ("train", "validation") for r in rows) * len(ORDER),
        ready_cities=len({x["group"] for x in inputs if x["kind"] == "full"}),
        max_edges=max((x.get("arcs", 0) for x in matrix), default=0),
        elapsed_median={k: statistics.median(v) for k, v in costs.items()},
        hours_to_freeze=round((FREEZE - start) / 3600, 2),
        worker_heartbeat=progress.get("updated"),
        errors=dict(errors),
        audit="archives" if export else "receipts",
    )
    if export:
        folder = ROOT / "snapshots" / str(time.time_ns())
        folder.mkdir(parents=True)
        table(folder / "coverage.csv", matrix, list(dict.fromkeys(k for x in matrix for k in x)))
        for s in ("train", "validation"):
            ids = {x["id"] for x in inputs if x["split"] == s}
            table(
                folder / (s + "_inputs.csv"),
                [x for x in inputs if x["id"] in ids],
                ["id", "path", "sha", "km", "area", "policy", "pattern"],
            )
            table(
                folder / (s + "_labels.csv"),
                [x for x in labels if x["id"] in ids],
                [
                    "id",
                    "level",
                    "offered",
                    "score",
                    "completion",
                    "score_se",
                    "stall_fraction",
                    "first",
                    "second",
                ],
            )
        stats["snapshot"] = folder.as_posix()
        stats["files"] = {p.name: d.sha(p) for p in folder.glob("*.csv")}
        save(folder / "manifest.json", stats)
        print(folder)
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--export", action="store_true")
    print(json.dumps(report(cli.parse_args().export), indent=2))
