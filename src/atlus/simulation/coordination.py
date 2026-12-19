"""Kingsland E2. One fixed downstream offset, no search over outcomes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import statistics as stats
import xml.etree.ElementTree as ET

import sumolib

from atlus.data import file_hash, write_json
from .corridor import approaches, generate, prepare, routing, simulate, write_table
from .experiment import run


LOADS = (80, 100, 120)
SEEDS = (101, 102, 103, 104)
TARGET = "GS_4685500739"
UPSTREAM = "GS_108586"


def offset(g, distance, speed, green, cycle):
    return round(g + distance / speed - green / 2) % cycle


def prepend(rows):
    """Extend initial demand by ten complete cycles without changing scored requests."""
    return [dict(r, id="extra_" + r["id"]) for r in rows if r["scheduled"] < 900] + [
        dict(r, scheduled=r["scheduled"] + 900) for r in rows
    ]


def verify_phases(base, changed, shift, cycle):
    if (
        len(base) != 2 * cycle
        or len(changed) != len(base)
        or any(value != base[(i - shift) % cycle] for i, value in enumerate(changed))
    ):
        raise ValueError("Signal states do not match the planned offset")


def paired_interval(gains):
    if len(gains) != 4:
        raise ValueError("All four pairs required")
    mean = stats.mean(gains)
    half = 3.182446305 * stats.stdev(gains) / 2  # 97.5% Student t, df=3
    return mean, mean - half, mean + half


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def warmup(out, s2, network, cfg, paths):
    checks = []
    for load in LOADS:
        folder = out / str(load)
        folder.mkdir()
        rows = generate(cfg, load, 101)
        original = s2 / str(load)
        prepare(folder, cfg, rows, paths)
        for name in ("requests.csv", "traffic.rou.xml"):
            if file_hash(folder / name) != file_hash(original / name):
                raise ValueError("Demand drift")
        longer = prepend(rows)
        extra = folder / "extended"
        extra.mkdir()
        prepare(extra, cfg, longer, paths)
        run(
            extra,
            "sumo",
            [
                "-n",
                str(network.resolve()),
                "-r",
                "traffic.rou.xml",
                "--seed",
                "101",
                "--end",
                "7200",
                "--no-step-log",
                "--statistic-output",
                "stats.xml",
                "--tripinfo-output",
                "trips.xml",
            ],
        )
        summary = ET.parse(extra / "stats.xml")
        trips = {
            t.get("id"): float(t.get("arrival"))
            for t in ET.parse(extra / "trips.xml").findall("tripinfo")
        }
        if (
            set(trips) != {r["id"] for r in longer}
            or int(summary.find("teleports").get("total"))
            or int(summary.find("safety").get("collisions"))
        ):
            raise ValueError("Invalid warm-up run")
        base = {r["id"]: float(r["elapsed"]) for r in read_csv(original / "N1/ledger.csv")}
        for length in (900, 3600):
            sample = [r for r in rows if 900 <= r["scheduled"] < 900 + length]
            short = stats.mean(base[r["id"]] for r in sample)
            long = stats.mean(trips[r["id"]] - 900 - r["scheduled"] for r in sample)
            checks.append(
                dict(load=load, seconds=length, short=short, long=long, delta=long - short)
            )
    write_table(out / "warmup.csv", checks)
    # Pilot screen only. Extra vehicles also advance the SUMO random stream.
    return all(abs(r["delta"]) <= (5 if r["seconds"] == 900 else 2) for r in checks)


def controller_check(folder, network):
    folder.mkdir()
    root = ET.Element("additional")
    for name in (UPSTREAM, TARGET):
        ET.SubElement(root, "timedEvent", type="SaveTLSStates", source=name, dest=name + ".xml")
    ET.ElementTree(root).write(folder / "check.add.xml")
    run(
        folder,
        "sumo",
        ["-n", str(network.resolve()), "-a", "check.add.xml", "--end", "180", "--no-step-log"],
    )
    return {
        name: [s.get("state") for s in ET.parse(folder / (name + ".xml")).getroot()]
        for name in (UPSTREAM, TARGET)
    }


def design(folder, network):
    graph = sumolib.net.readNet(str(network), withInternal=True)
    a, b = graph.getEdge("-195361748#3"), graph.getEdge("-1068558754")
    path, distance = graph.getShortestPath(
        a, b, withInternal=True, fromPos=a.getLength(), vClass="passenger"
    )
    speed = a.getSpeed()
    if not path or not 200 <= distance <= 210 or speed != 8.94:
        raise ValueError("Changed corridor")
    base = controller_check(folder / "reference", network)
    for name, idx in ((UPSTREAM, 1), (TARGET, 11)):
        if [s[idx] in "Gg" for s in base[name]] != ([True] * 42 + [False] * 48) * 2:
            raise ValueError("Changed through green")
    shift = offset(0, distance, speed, 42, 90)
    content = network.read_bytes()
    old = f'<tlLogic id="{TARGET}" type="static" programID="0" offset="0">'.encode()
    if content.count(old) != 1 or not shift:
        raise ValueError("No unique offset change")
    candidate = folder / "offset.net.xml"
    candidate.write_bytes(
        content.replace(old, old.replace(b'offset="0"', f'offset="{shift}"'.encode()))
    )
    changed = controller_check(folder / "modified", candidate)
    verify_phases(base[UPSTREAM], changed[UPSTREAM], 0, 90)
    verify_phases(base[TARGET], changed[TARGET], shift, 90)
    return candidate, dict(
        distance=distance,
        speed=speed,
        shift=shift,
        upstream=UPSTREAM,
        downstream=TARGET,
        cycle=90,
        green=42,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    e0 = args.reference / "manifest.json"
    s2 = args.baseline / "manifest.json"
    initial = json.loads(e0.read_text())
    baseline = json.loads(s2.read_text())
    network = args.reference / "N1/base.net.xml"
    if (
        not initial["passed"]
        or baseline["reference"] != file_hash(e0)
        or file_hash(network) != initial["outputs"]["N1/base.net.xml"]
    ):
        raise ValueError("E0 reference mismatch")
    cfg, paths = baseline["config"], baseline["paths"]
    net = sumolib.net.readNet(str(network))
    if routing(cfg, net) != paths:
        raise ValueError("Changed routes")
    lanes = approaches(initial["site"], net, paths)
    out.mkdir(parents=True)
    if not warmup(out, args.baseline, network, cfg, paths):
        raise ValueError("Loading sensitivity exceeds pilot limits")
    candidate, timing = design(out, network)
    networks = {"base": network, "shift": candidate}
    frozen = dict(
        timing=timing,
        loads=LOADS,
        seeds=SEEDS,
        primary_load=100,
        scope="Exploratory. No policy threshold or field data.",
        inputs={
            str(f): file_hash(f)
            for f in [e0, s2, network, candidate, *Path(__file__).parent.glob("*.py")]
        },
        pairs={},
    )
    jobs = []
    for load in LOADS:
        for seed in SEEDS:
            pair = f"{load}/{seed}"
            folder = out / pair
            folder.mkdir(parents=True)
            rows = generate(cfg, load, seed)
            prepare(folder, cfg, rows, paths)
            frozen["pairs"][pair] = {
                name: file_hash(folder / name) for name in ("requests.csv", "traffic.rou.xml")
            }
            jobs.extend(
                (folder / name, file, cfg, lanes, seed, rows) for name, file in networks.items()
            )
    write_json(out / "frozen.json", frozen)
    with ThreadPoolExecutor(max_workers=3) as pool:
        reports = list(pool.map(lambda job: simulate(*job), jobs))
    if not all(r["passed"] for r in reports):
        raise ValueError("Incomplete pairs, inspect ledgers")


if __name__ == "__main__":
    main()
