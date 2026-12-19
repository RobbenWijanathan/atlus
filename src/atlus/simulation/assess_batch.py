"""Reconcile each request with SUMO and compare route choices on fixed station sites."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median
import xml.etree.ElementTree as ET

from atlus.data import write_json
from .assess_catalog import station_screen, rank
from .experiment import run
from .mobility import table
from .tiles import ROOT, catalog


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def reconcile(row, requests, exceptions, finished):
    ids = {r["request_id"] for r in requests}
    failures = {r["request_id"] for r in exceptions}
    if (
        len(ids) != len(requests)
        or len(ids) != row["requested"]
        or len(failures) != len(exceptions)
        or len(set(finished)) != len(finished)
        or len(finished) != row["arrived"]
        or failures.intersection(finished)
        or ids != failures.union(finished)
        or row["routed"] != len(finished) + sum(e["reason"] == "unfinished" for e in exceptions)
    ):
        raise ValueError(f"Request accounting failed for {row['city_id']}")
    clean = not (exceptions or row["teleports"] or row["collisions"])
    if clean != (row["status"] == "clean") or any(
        clean != (row[k] is not None) for k in ("speed_kmh", "mean_seconds")
    ):
        raise ValueError("Score eligibility mismatch")


def audit(folder, requests, baseline):
    cities = {r["city_id"] for r in catalog()}
    recorded = read(folder / "coverage.csv")
    if len(recorded) != len(cities) or cities != {r["city_id"] for r in recorded}:
        raise ValueError("Incomplete catalog")
    rows = []
    for record in recorded:
        city = record["city_id"]
        path = folder / city
        if record["status"] == "no_extract":
            continue
        row = json.loads((path / "result.json").read_text())
        if row["status"] == "error" or any(
            record[k] != ("" if v is None else str(v)) for k, v in row.items()
        ):
            raise ValueError(f"Failed or inconsistent run {city}")
        finished = [
            v.get("id")
            for v in ET.parse(path / "info.xml").findall("tripinfo")
            if float(v.get("arrival")) >= 0 and not v.get("vaporized")
        ]
        reconcile(row, read(requests / (city + ".csv")), read(path / "exceptions.csv"), finished)
        rows.append(row)
    summary = dict(
        status=dict(Counter(r["status"] for r in recorded)),
        totals={
            k: sum(r[k] for r in rows)
            for k in ("requested", "routed", "arrived", "teleports", "collisions")
        },
        median_sumo_seconds=median(r["sumo_s"] for r in rows),
    )
    sources = {r["city_id"]: r for r in read(baseline / "coverage.csv")}
    paired = [
        (r["speed_kmh"], float(sources[r["city_id"]]["center_speed"]))
        for r in rows
        if r["status"] == "clean"
        and sources[r["city_id"]]["center_speed"]
        and sources[r["city_id"]]["destination_basis"] == "nonresidential"
    ]
    if len(paired) >= 3:
        summary["speed_screen"] = dict(
            cities=len(paired),
            rank=rank(*zip(*paired)),
            mean_difference_kmh=mean(x - y for x, y in paired),
        )
    return summary


def traversals(path):
    return {
        v.get("id"): v.find("route").get("edges").split() for v in ET.parse(path).findall("vehicle")
    }


def compare(folder, baseline, seed):
    stations = read(baseline / "station_candidates.csv")
    for item in stations:
        for k in ("distance_m", "observed_daily", "modeled", "uniform"):
            item[k] = float(item[k])
    sites = station_screen(stations, 75)
    samples = []
    for site in sites:
        city = site["city_id"]
        path = folder / city
        # Vary each link cost by a factor between 1 and 1.2 for each search.
        split_dir = path / "split"
        split_dir.mkdir(exist_ok=True)
        log = run(
            split_dir,
            "duarouter",
            [
                "-n",
                "../base.net.xml",
                "-r",
                "../trips.xml",
                "-o",
                "split.rou.xml",
                "--junction-taz",
                "--ignore-errors",
                "--no-step-log",
                "--seed",
                str(seed),
                "--weights.random-factor",
                "1.2",
                "--xml-validation",
                "never",
            ],
        )
        write_json(path / "split_command.json", log)
        links = {
            e.get("id"): tuple(sorted((e.get("from"), e.get("to"))))
            for e in ET.parse(path / "base.net.xml").findall("edge")
            if e.get("from")
        }
        fixed, split = (
            traversals(path / name) for name in ("assigned.rou.xml", "split/split.rou.xml")
        )
        common = fixed.keys() & split.keys()
        loads = [
            Counter(links[edge] for key in common for edge in routes[key])
            for routes in (fixed, split)
        ]
        for item in stations:
            if item["city_id"] == city:
                edge = tuple(sorted((item["u"], item["v"])))
                item["modeled"], item["uniform"] = (load[edge] for load in loads)
        samples.append(
            dict(
                city_id=city,
                common=len(common),
                fixed=len(fixed),
                split=len(split),
                changed=sum(fixed[k] != split[k] for k in common),
            )
        )
    results = station_screen(stations, 75)
    if [(r["city_id"], r["stations"]) for r in sites] != [
        (r["city_id"], r["stations"]) for r in results
    ]:
        raise ValueError("Station set changed")
    table(folder / "route_samples.csv", samples)
    table(
        folder / "route_checks.csv",
        [
            dict(
                city_id=r["city_id"],
                stations=r["stations"],
                fixed_rank=r["modeled"],
                split_rank=r["uniform"],
                fixed_tv=r["modeled_tv"],
                split_tv=r["uniform_tv"],
                equal_tv=r["equal_tv"],
            )
            for r in results
        ],
    )
    return {
        k: dict(n=len(values), mean=mean(values) if values else None)
        for k in ("modeled", "uniform", "modeled_tv", "uniform_tv", "equal_tv")
        for values in [[r[k] for r in results if r[k] is not None]]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "major")
    parser.add_argument("--baseline", type=Path, default=ROOT / "v2")
    parser.add_argument("--requests", type=Path, default=ROOT / "requests")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    report = audit(args.output, args.requests, args.baseline)
    if args.compare:
        seed = json.loads((args.requests / "manifest.json").read_text())["seed"]
        report["route_check"] = compare(args.output, args.baseline, seed)
    print(report)
    write_json(args.output / "summary.json", report)
