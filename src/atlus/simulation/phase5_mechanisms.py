"""Development-only bank reconstruction for matching road sizes."""

import csv
import io
import json
from pathlib import Path
import zipfile
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as ET
import numpy as np
from .r4p5_data import ROOT, sha
from .r4_score import utility
from .phase5_transfer import check_inputs, Panel

REPORT = Path("dataset/reports/mobility_data_pilot")


def records(folder, name):
    return list(csv.DictReader((folder / name).read_text().splitlines()))


def lookup():
    banks = {}
    for line in records(REPORT, "r4_3f_inventory.csv"):
        if line["category"] != "train":
            continue
        f = Path(line["folder"])
        if (
            sha(f / "verified.json") != line["marker"]
            or sha(f / "cases.csv")
            != json.loads((f / "verified.json").read_bytes())["files"]["cases.csv"]
        ):
            raise ValueError("Changed inventory")
        for x in records(f, "cases.csv"):
            banks[x["key"]] = (f / (x["key"] + ".zip"), x["archive"])
    inputs = records(REPORT, "r4_3f_train_inputs.csv")
    conditions = {
        x["key"]: tuple(x[k] for k in ("graph", "controls", "km", "workload", "radius"))
        for x in inputs
    }
    low = {conditions[x["key"]]: x["key"] for x in inputs if x["offered"] == "125"}
    paths = {}
    for x in records(REPORT, "r4_3f_train_pairs.csv"):
        for side, col in [("parent", "original_cases"), ("child", "edited_cases")]:
            paths[x[side]] = [banks[k] for k in x[col].split("|")]
    return {k: [paths[low[c]], paths[k]] for k, c in conditions.items() if c in low and k in paths}


def analyze(arg):
    path, digest = arg
    if sha(path) != digest:
        raise ValueError("Bank digest")
    with zipfile.ZipFile(path) as z:
        ledger = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
        trips = {x.get("id"): x for x in ET.fromstring(z.read("trips.xml")).iter("tripinfo")}
        result = json.loads(z.read("result.json"))
        end = ET.fromstring(z.read("summary.xml")).findall("step")[-1]
        if int(end.get("teleports")):
            raise ValueError("Unexpected teleport")
    vals = np.zeros((len(ledger), 6))
    for i, r in enumerate(ledger):
        if r["status"] not in ("arrived", "unfinished", "not_inserted"):
            continue
        dist = float(r["distance"])
        walk = 0.72 * (float(r["walk_start"]) + float(r["walk_end"]))
        vals[i, 0] = utility(dist, 0.09 * float(r["route_m"]) + walk)
        if r["status"] != "arrived":
            continue
        trip = trips[r["id"]]
        time = float(r["arrival"]) - float(r["scheduled"]) + walk
        idle = float(trip.get("waitingTime")) + float(trip.get("departDelay"))
        vals[i, 1:] = [vals[i, 0], utility(dist, time - idle), utility(dist, time), 100, idle]
    proxy, arrived_proxy, removed, service, completion, idle = vals.mean(0)
    if not np.isclose(service, result["points"], rtol=0, atol=1e-7):
        raise ValueError("Service drift")
    return dict(
        seed=result["seed"],
        proxy=proxy,
        service=service,
        completion=completion,
        failure=proxy - arrived_proxy,
        moving=arrived_proxy - removed,
        waiting=removed - service,
        idle=idle,
        halting=int(end.get("halting")),
        time=float(end.get("time")),
        load=len(ledger),
        counts=result["counts"],
        archive=str(path),
    )


def main():
    p = Panel()
    check_inputs(p)
    paths = lookup()
    jobs = {}
    for i, r in enumerate(p.rows):
        if not r["profile"] or r["width"] > 5:
            continue
        if not np.all(np.load(p.paths[i])["arc"][:, 2] == 40):
            raise ValueError("Expected uniform speed")
        if r["real"]:
            f = ROOT.parent / "r4d" / r["group"] / str(r["width"])
            cases = json.loads((f / "record.json").read_bytes())["cases"]
            sets = [
                [(f / x["file"], x["sha"]) for x in cases if x["load"] == n] for n in (125, 2000)
            ]
        else:
            sets = paths[r["key"]]
        jobs[i] = sets
    todo = list(dict.fromkeys(t for sets in jobs.values() for items in sets for t in items))
    print(len(todo), "archives", flush=True)
    with ProcessPoolExecutor(4) as pool:
        by = dict(zip(todo, pool.map(analyze, todo, chunksize=3), strict=True))
    out = {}
    for i, sets in jobs.items():
        row = [[by[t] for t in items] for items in sets]
        for j, items in enumerate(row):
            if {v["load"] for v in items} != {125 if j == 0 else 2000}:
                raise ValueError("Load mismatch")
            np.testing.assert_allclose(
                np.mean([[v["service"], v["completion"]] for v in items], 0),
                100 * p.y[i, j],
                atol=1e-7,
            )
        out[i] = row
    (ROOT / "mechanisms.json").write_text(json.dumps(out, allow_nan=False))
    print(len(out), "profiles")


if __name__ == "__main__":
    main()
