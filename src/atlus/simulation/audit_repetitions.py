"""Verify every observed repetition from input routes, request ledger and independent SUMO outputs."""

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from atlus.data import file_hash
from .assess_geometry import read
from .assess_inbound import matched, verify_stats
from .assess_layer_a import verify_cell
from .geometry import REPORT, table, catalog
from .repeat_inbound import OUT, BANKS, LOADS, engines, cell_name


def trace(path, running, waiting):
    steps = ET.parse(path / "summary.xml").findall("step")
    if [float(s.get("time")) for s in steps] != list(range(0, 7200, 60)):
        raise ValueError("Bad sample times")
    samples = {
        int(float(s.get("time"))): int(s.get("running")) + int(s.get("waiting")) for s in steps
    }
    samples[7200] = running + waiting
    if any(samples[t + 60] > samples[t] for t in range(3600, 7200, 60)):
        raise ValueError("Unexpected new requests in clearance")
    return dict(
        active_1800=samples[1800],
        active_3600=samples[3600],
        active_5400=samples[5400],
        active_7200=samples[7200],
        flat_final_30m=int(samples[5400] == samples[7200] > 0),
    )


def inputs(path, manifest, b, d, n, city):
    if (
        manifest["city_id"],
        manifest["seed"],
        manifest["engine"],
        manifest["requested"],
        manifest["work"],
    ) != (city, b, d, n, "inbound"):
        raise ValueError("Manifest mismatch")
    if (
        manifest["status"] != "complete"
        or manifest["missing_turn"]
        or manifest["collisions"]
        or manifest["teleports"]
    ):
        raise ValueError("Invalid run " + str(path))
    if file_hash(path / "routes.xml") != manifest["route_hash"]:
        raise ValueError("Route hash mismatch")
    requests = read(path / "requests.csv")
    routes = {}
    for vehicle in ET.parse(path / "routes.xml").findall("vehicle"):
        key = vehicle.get("id")
        if key in routes:
            raise ValueError("Duplicate vehicle")
        routes[key] = (
            vehicle.get("depart"),
            vehicle.get("departPos"),
            vehicle.get("arrivalPos"),
            vehicle.find("route").get("edges"),
        )
    if set(routes) != {r["id"] for r in requests if r["status"] != "no_path"}:
        raise ValueError("Routing mismatch")
    for r in requests:
        if not 3000 <= float(r["distance"]) < 6000 or not 0 <= int(r["scheduled"]) < 3600:
            raise ValueError("Workload mismatch")
        if r["id"] in routes and routes[r["id"]][0] != r["scheduled"]:
            raise ValueError("Departure mismatch")
    return routes


def audit_bank(root, b):
    records = []
    reference = {}
    for d in engines(b):
        previous = {}
        for n in LOADS:
            path = root / cell_name(b, d, n)
            r = json.loads((path / "result.json").read_bytes())
            routes = inputs(path, r, b, d, n, root.name)
            pairs, outcomes, utilities = verify_cell(path, r)
            verify_stats(path, r, outcomes)
            # Compare every chosen endpoint, schedule, reachability and assigned route.
            current = {k: (v, routes.get(k)) for k, v in pairs.items()}
            if n in reference and reference[n] != current:
                raise ValueError("Different demand between engine seeds")
            reference[n] = current
            matched(previous, current)
            if not previous:
                previous = current
            unfinished, waiting = outcomes["unfinished"], outcomes["not_inserted"]
            row = dict(
                city_id=root.name,
                bank=b,
                engine=d,
                load=n,
                proposals=r["proposals"],
                points=r["points"],
                common_points=100 * math.fsum(utilities[k] for k in previous) / len(previous),
                no_path=r["no_path"],
                arrived=r["arrived"],
                running=unfinished,
                waiting=waiting,
                backlog=(unfinished + waiting) / n,
                seconds=r["seconds"],
                route_hash=r["route_hash"],
                **trace(path, unfinished, waiting),
            )
            records.append(row)
    return records


def audit(out=OUT):
    design = json.loads((out / "design.json").read_bytes())
    cities = sorted(
        r["city_id"]
        for r in read(REPORT / "geometry_cohort.csv")
        if r["pilot"] == "True" and r["split"] == "development"
    )
    if (
        len(cities) != 24
        or cities != design["cities"]
        or list(BANKS) != design["banks"]
        or list(LOADS) != design["loads"]
        or file_hash(REPORT / "reliability_protocol.md") != design["protocol"]
    ):
        raise ValueError("Design changed")
    for name, expected in design["files"].items():
        if file_hash(Path(__file__).with_name(name)) != expected:
            raise ValueError("Source changed " + name)
    hashes = {r["city_id"]: r["graph_sha256"] for r in catalog()}
    records = []
    for city in cities:
        root = out / city
        expected = dict(graph=hashes[city], network=file_hash(root / "base.net.xml"))
        if json.loads((root / "sources.json").read_bytes()) != expected or list(
            root.glob("*.error.json")
        ):
            raise ValueError("Incomplete city or changed source " + city)
        for b in BANKS:
            records.extend(audit_bank(root, b))
    if len(records) != 480 or sum(r["load"] for r in records) != 1200000:
        raise ValueError("Incomplete experiment")
    table(REPORT / "reliability_runs.csv", records)
    return records


if __name__ == "__main__":
    print("Audited", len(audit()), "runs")
