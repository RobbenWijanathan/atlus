"""Recover compact, development-only road labels. Exact trip reproduction is mandatory."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from .experiment import run, binary
from .r4p5_data import sha

OUT = Path("dataset/outputs/r4p8")
D = OUT.parent / "r4p6d"
REPORT = Path("dataset/reports/mobility_data_pilot/r4_phase8_protocol.md")


def read(p):
    return json.loads(p.read_bytes())


def loops(leader):
    done = set()
    result = set()
    for start in leader:
        v = start
        path = {}
        while v in leader and v not in done and v not in path:
            path[v] = len(path)
            v = leader[v]
        if v in path:
            cycle = list(path)[path[v] :]
            if len(cycle) < 2:
                raise ValueError("Self-leader")
            result.update(cycle)
        done.update(path)
    return result


def stationary(frame):
    vehicles = {v.get("id"): v for v in frame}
    if len(vehicles) != len(frame):
        raise ValueError("Vehicle IDs")
    out = {}
    for k, v in vehicles.items():
        if float(v.get("speed")) >= 0.1:
            continue
        lead = v.get("leaderID")
        if lead and (lead == k or lead not in vehicles):
            raise ValueError("Missing leader")
        out[k] = (v.get("lane"), float(v.get("pos")), lead, float(v.get("leaderGap", "inf")))
    return out


def persistent(frames):
    prev, mid, cur = frames
    same = {}
    leaders = {}
    for k in prev.keys() & mid.keys() & cur.keys():
        lane, pos, lead, gap = cur[k]
        if all(x[k][0] == lane and abs(x[k][1] - pos) <= 0.5 for x in (prev, mid)):
            same[k] = lane
            if lead and prev[k][2] == lead == mid[k][2]:
                leaders[k] = (lead, max(prev[k][3], mid[k][3], gap))
    cyc = [
        loops({k: v for k, (v, d) in leaders.items() if v in same and d <= cut}) for cut in (25, 3)
    ]
    return same, cyc


def summary(data):
    return [
        (
            x.get("time"),
            *(
                int(x.get(k))
                for k in (
                    "running",
                    "halting",
                    "waiting",
                    "arrived",
                    "inserted",
                    "ended",
                    "teleports",
                    "collisions",
                )
            ),
        )
        for x in ET.fromstring(data).findall("step")
    ]


def trips(data):
    return [{k: v for k, v in x.attrib.items() if k != "devices"} for x in ET.fromstring(data)]


def replay(job):
    h = job["digest"]
    dest = OUT / "traces" / (h + ".npz")
    receipt = OUT / "traces" / (h + ".json")
    if receipt.exists():
        result = read(receipt)
        if sha(dest) != result["sha"] or result["job"] != job:
            raise ValueError("Stale replay")
        return result
    path = D / "banks" / (h + ".zip")
    if sha(path) != job["sha"]:
        raise ValueError("Changed baseline")
    with TemporaryDirectory(dir=OUT) as folder, zipfile.ZipFile(path) as z:
        wd = Path(folder)
        for item in ["base.net.xml", "drivers.xml"]:
            (wd / item).write_bytes(z.read(item))
        spec = json.loads(z.read("score.json"))
        orig = summary(z.read("summary.xml"))
        result = run(
            wd,
            "sumo",
            spec["args"]
            + [
                "--fcd-output",
                "positions.xml",
                "--device.fcd.period",
                "60",
                "--fcd-output.max-leader-distance",
                "25",
            ],
            timeout=240,
        )
        if result["warnings"] or trips(z.read("trips.xml")) != trips(
            (wd / "trips.xml").read_bytes()
        ):
            raise ValueError("Trip drift or warnings")
        if orig != summary((wd / "summary.xml").read_bytes()):
            raise ValueError("Count drift")
        nr = job["roads"]
        road = np.zeros((71, nr), dtype=np.uint16)
        counts = []
        frames = [{}, {}]
        for _, elem in ET.iterparse(wd / "positions.xml", events=["end"]):
            if elem.tag != "timestep":
                continue
            t = float(elem.get("time"))
            if t > 4200:
                break
            index = len(counts)
            if t != 60 * index or t != float(orig[index][0]) or len(elem) != orig[index][1]:
                raise ValueError(f"Frame mismatch {t} {len(elem)} {orig[index][:3]}")
            frames = [*frames[-2:], stationary(elem)]
            still, cycles = persistent(frames)
            internal = 0
            for lane in still.values():
                if lane.startswith(":"):
                    internal += 1
                elif lane.startswith("e") and lane.endswith("_0") and 0 <= int(lane[1:-2]) < nr:
                    road[index, int(lane[1:-2])] += 1
                else:
                    raise ValueError("Unknown lane")
            counts.append(
                [len(elem), len(frames[-1]), len(still), internal, len(cycles[0]), len(cycles[1])]
            )
            elem.clear()
        if len(counts) != 71 or not np.array_equal(
            road.sum(1), np.subtract(*np.asarray(counts)[:, 2:4].T)
        ):
            raise ValueError("Frame coverage")
        temp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(temp, road=road, counts=np.array(counts, dtype=np.int32))
        temp.replace(dest)
        record = dict(
            job=job,
            sha=sha(dest),
            seconds=result["seconds"],
            fcd_bytes=(wd / "positions.xml").stat().st_size,
        )
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(receipt)
        return record


def tasks():
    evidence = read(REPORT.with_name("r4_phase7_evidence.json"))
    for file in (D / "manifest.json", D / "verified.json"):
        if sha(file) != evidence["inputs"][str(file)]:
            raise ValueError("Previous trial changed")
    ledger = read(D / "verified.json")["good"]
    panel = OUT.parent / "r4p7/panel"
    rows = {r["key"]: r for r in read(panel / "index.json")["rows"] if r["real"]}
    jobs = []
    for m in read(D / "manifest.json"):
        key = m["key"]
        with np.load(panel / "maps" / (key + ".npz")) as z:
            nr = len(z["arc"])
        for j in m["jobs"]:
            if j["arm"] == "baseline" and j["cohort"] == "fresh" and j["load"] == 2000:
                h = j["digest"]
                if h not in rows[key]["bank_ids"][1][2:] or ledger[h]["seed"] != j["seed"]:
                    raise ValueError("Job identity")
                jobs.append(
                    dict(
                        key=key,
                        city=m["city"],
                        digest=h,
                        roads=nr,
                        sha=ledger[h]["sha"],
                        seed=j["seed"],
                        H=int(ledger[h]["state"] == "standstill"),
                    )
                )
    if (
        len(jobs) != 228
        or len(set(x["seed"] for x in jobs)) != 228
        or sum(x["H"] for x in jobs) != 42
    ):
        raise ValueError("Enrollment")
    return jobs


def campaign():
    (OUT / "traces").mkdir(parents=True, exist_ok=True)
    jobs = tasks()
    # A positive and negative control before the full batch. They count in final coverage.
    for flag in [1, 0]:
        print(replay(next(j for j in jobs if j["H"] == flag))["seconds"], flush=True)
    config = dict(
        jobs=jobs, code=sha(Path(__file__)), binary=sha(binary("sumo")), protocol=sha(REPORT)
    )
    lock = OUT / "lock.json"
    if lock.exists() and read(lock) != config:
        raise ValueError("Design drift")
    lock.write_text(json.dumps(config, sort_keys=True))
    with ProcessPoolExecutor(6) as pool:
        futures = {pool.submit(replay, j): j for j in jobs}
        good = {}
        errors = {}
        for i, future in enumerate(as_completed(futures), 1):
            h = futures[future]["digest"]
            try:
                good[h] = future.result()
            except Exception as ex:
                errors[h] = repr(ex)
            if i % 20 == 0 or i == len(jobs):
                print(i, len(errors), flush=True)
    (OUT / "verified.json").write_text(
        json.dumps(dict(good=good, errors=errors, lock=sha(lock)), sort_keys=True)
    )


if __name__ == "__main__":
    campaign()
