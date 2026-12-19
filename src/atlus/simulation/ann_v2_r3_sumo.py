"""Resumable R3 matched/regenerated panel. One verified archive per case."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import traceback
import xml.etree.ElementTree as ET
import zipfile

from .ann_v2_bundle import dump, sha
from .ann_v2_r3_stage import materialize
from .ann_v2_r3_edits import rank
from .experiment import binary, run
from .geometry import ROOT
from .plan_inbound_v2 import REPORT, read
from .sumo_v2 import outcomes

OUT = ROOT / "r3_matched_01"
REGISTRY = {
    "city": "266dca0ea63f9dcbe9e0167ad657421e6a04ec4ae2d198558bb6b15b5b096d03",
    "synthetic": "f9e1e98ac8d4f8df4ee14a0cbf8c02fde207bca90469541d5ad6402cdfe0ab59",
}


def jobs():
    rows = []
    for kind, digest in REGISTRY.items():
        path = REPORT / f"ann_v2_r3_{kind}_cases.csv"
        if sha(path) != digest:
            raise ValueError("Registry changed " + kind)
        rows.extend(read(path))
    lookup = {r["case"]: r for r in rows}
    if len(lookup) != len(rows) or len(rows) != 4800:
        raise ValueError("Invalid R3 panel")
    for r in rows:
        p = lookup[r["parent_case"]]
        if any(p[k] != r[k] for k in ("fold", "bank_sha256", "driver", "parent", "policy", "bank")):
            raise ValueError("Unpaired requests")
    # Keep each comparison adjacent so complete contrasts arrive throughout the study.
    return sorted(
        rows, key=lambda r: (rank("order-r3", r["parent_case"]), r["edit"] != "parent", r["edit"])
    )


def basename(row):
    return row["case"].replace("|", "--")


def verify(path, row):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt case")
        record = json.loads(z.read("result.json"))
        if (
            record["case"] != row
            or sum(record["counts"].values()) != 4000
            or not 0 <= record["points"] <= 100
            or "outcomes.csv" not in z.namelist()
        ):
            raise ValueError("Wrong case or accounting")
        return record


def cached(row):
    path = OUT / "done" / (basename(row) + ".zip")
    if not path.exists():
        return None
    try:
        return verify(path, row)
    except (KeyError, ValueError, zipfile.BadZipFile, EOFError):
        path.replace(OUT / "errors" / (path.name + str(time.time_ns())))
        return None


def execute(row):
    key = basename(row)
    path = OUT / "done" / (key + ".zip")
    try:
        with TemporaryDirectory(dir=OUT / "scratch") as tmp:
            folder = Path(tmp) / "case"
            try:
                meta = materialize(row, "matched", "regenerated", folder)
                info = run(folder, "sumo", meta["simulation_arguments"], timeout=1800)
                stats = ET.parse(folder / "stats.xml")
                if int(stats.find("teleports").get("total")) or int(
                    stats.find("safety").get("collisions")
                ):
                    raise ValueError("Teleports or collisions")
                points = outcomes(folder)
                trips = read(folder / "outcomes.csv")
                counts = Counter(t["status"] for t in trips)
                if (
                    len(trips) != 4000
                    or {int(t["id"]) for t in trips} != set(range(4000))
                    or counts["no_path"] != 4000 - meta["routed"]
                    or set(counts) - {"arrived", "unfinished", "not_inserted", "no_path"}
                ):
                    raise ValueError("Request accounting mismatch")
                record = dict(
                    case=row,
                    points=points,
                    counts=counts,
                    seconds=info["seconds"],
                    warnings=info["warnings"],
                    backlog=counts["unfinished"] + counts["not_inserted"],
                )
                dump(folder / "result.json", record)
                partial = Path(tmp) / "complete.zip"
                with zipfile.ZipFile(
                    partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
                ) as z:
                    for leaf in (
                        "r3.json",
                        "result.json",
                        "outcomes.csv",
                        "stats.xml",
                        "summary.xml",
                        "sumo.log",
                        "links.xml.gz",
                        "netconvert.log",
                    ):
                        if (folder / leaf).is_file():
                            z.write(folder / leaf, leaf)
                verify(partial, row)
                with partial.open("rb+") as f:
                    os.fsync(f.fileno())
                partial.replace(path)
                return record
            except Exception:
                for filename in ("netconvert.log", "sumo.log", "stats.xml"):
                    if (folder / filename).exists():
                        shutil.copyfile(folder / filename, OUT / "errors" / (key + "-" + filename))
                raise
    except Exception:
        (OUT / "errors" / (key + ".txt")).write_text(traceback.format_exc(), encoding="utf8")
        return None


def main(workers):
    for name in ("done", "scratch", "errors"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    import msvcrt

    lock = (OUT / "running.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    spec = dict(
        registries=REGISTRY,
        binaries={k: sha(binary(k)) for k in ("sumo", "netconvert")},
        code={
            p: sha(Path(__file__).with_name(p + ".py"))
            for p in (
                "ann_v2_r3_stage",
                "ann_v2_r3_edits",
                "sumo_v2",
                "policy_v2",
                "net_v2",
                "routing_v2",
            )
        },
    )
    if (OUT / "spec.json").exists() and json.loads((OUT / "spec.json").read_bytes()) != spec:
        raise ValueError("Inputs changed, keep campaign versions separate")
    dump(OUT / "spec.json", spec)
    rows = jobs()
    done = {row["case"] for row in rows if cached(row)}
    pending = iter(row for row in rows if row["case"] not in done)
    failed = set()
    running = {}
    consecutive = 0

    def publish(status):
        dump(
            OUT / "progress.json",
            dict(
                status=status,
                pid=os.getpid(),
                workers=workers,
                total=len(rows),
                done=len(done),
                remaining=len(rows) - len(done),
                failed=sorted(failed),
                active=list(running.values()),
                updated=time.time(),
            ),
        )

    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            pause = (OUT / "PAUSE").exists() or consecutive >= max(8, workers)
            while not pause and len(running) < workers:
                row = next(pending, None)
                if row is None:
                    break
                running[pool.submit(execute, row)] = row["case"]
            publish("draining" if pause else "running")
            if not running:
                break
            for fut in wait(running, return_when=FIRST_COMPLETED).done:
                key = running.pop(fut)
                result = fut.result()
                if result:
                    done.add(key)
                    consecutive = 0
                else:
                    failed.add(key)
                    consecutive += 1
                print(len(done), key, "ok" if result else "failed", flush=True)
    publish("complete" if len(done) == len(rows) else "paused" if pause else "review")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    main(parser.parse_args().workers)
