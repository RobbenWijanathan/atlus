"""Low-flow synthetic smoke test. No inference about actual peak traffic."""

import argparse
import csv
import json
from pathlib import Path
import random
import statistics
import xml.etree.ElementTree as ET

from atlus.data import file_hash, write_json
from .experiment import run


def requests(seed):
    """Fifteen passenger cars per direction in each 15-minute interval."""
    rng = random.Random(seed)
    rows = []
    for start in range(0, 5400, 900):
        for direction in ("north", "south"):
            for _ in range(15):
                rows.append(
                    dict(
                        id=f"v{len(rows)}",
                        direction=direction,
                        scheduled=start + rng.randrange(900),
                    )
                )
    return sorted(rows, key=lambda r: r["scheduled"])


def score(rows, trips, incidents):
    planned = {r["id"]: r["scheduled"] for r in rows}
    arrivals = {
        t["id"]: float(t["arrival"])
        for t in trips
        if not t.get("vaporized") and float(t["arrival"]) >= 0
    }
    ids = {t["id"] for t in trips}
    if len(planned) != len(rows) or len(ids) != len(trips) or not ids <= planned.keys():
        raise ValueError("Unmatched or duplicate IDs")
    measured = {key for key, t in planned.items() if 900 <= t < 4500}
    times = [arrivals[k] - planned[k] for k in sorted(measured & arrivals.keys())]
    valid = bool(times) and len(arrivals) == len(planned) and not incidents and min(times) >= 0
    return dict(
        requested=len(rows),
        arrived=len(arrivals),
        measured=len(measured),
        completed=len(times),
        incidents=incidents,
        passed=valid,
        seconds=statistics.mean(times) if valid else None,
    )


def smoke(reference, output, seed):
    manifest = json.loads((reference / "manifest.json").read_text())
    if not manifest["passed"]:
        raise ValueError("E0 has not passed")
    for name in ("N1/base.net.xml", "N1/probes.rou.xml"):
        if file_hash(reference / name) != manifest["outputs"][name]:
            raise ValueError(f"Changed E0 artifact {name}")
    output.mkdir(parents=True, exist_ok=False)
    rows = requests(seed)
    with (output / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    root = ET.Element("routes")
    probes = ET.parse(reference / "N1/probes.rou.xml").findall("vehicle")
    for direction, probe in zip(("north", "south"), probes[-2:]):
        ET.SubElement(root, "route", id=direction, edges=probe.find("route").get("edges"))
    for r in rows:
        ET.SubElement(
            root,
            "vehicle",
            id=r["id"],
            depart=str(r["scheduled"]),
            route=r["direction"],
            departLane="best",
        )
    ET.ElementTree(root).write(output / "trips.rou.xml")
    config = ET.Element("configuration")
    inputs = ET.SubElement(config, "input")
    ET.SubElement(inputs, "net-file", value=str((reference / "N1/base.net.xml").resolve()))
    ET.SubElement(inputs, "route-files", value="trips.rou.xml")
    ET.SubElement(ET.SubElement(config, "time"), "end", value="6300")
    ET.SubElement(ET.SubElement(config, "random_number"), "seed", value=str(seed))
    ET.ElementTree(config).write(output / "run.sumocfg")
    execution = run(
        output,
        "sumo",
        [
            "-c",
            "run.sumocfg",
            "--no-step-log",
            "--tripinfo-output",
            "trips.xml",
            "--tripinfo-output.write-unfinished",
            "--statistic-output",
            "statistics.xml",
            "--xml-validation",
            "never",
        ],
    )
    stats = ET.parse(output / "statistics.xml")
    incidents = int(stats.find("teleports").get("total")) + int(
        stats.find("safety").get("collisions")
    )
    trips = [t.attrib for t in ET.parse(output / "trips.xml").findall("tripinfo")]
    report = score(rows, trips, incidents)
    write_json(
        output / "result.json",
        dict(
            report,
            execution=execution,
            reference_hash=file_hash(reference / "manifest.json"),
            seed=seed,
            source_hash=file_hash(__file__),
            requests_hash=file_hash(output / "requests.csv"),
        ),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    report = smoke(args.reference, args.output, args.seed)
    print(report)
    if not report["passed"]:
        raise SystemExit("Smoke test failed")
