"""Audit one nested four-load inbound diagnostic, without pooling earlier runs."""

from collections import Counter
import math
from .sensitivity import utilities
import xml.etree.ElementTree as ET

import numpy as np
from scipy.stats import spearmanr

from .assess_geometry import read
from .assess_layer_a import verify_cell
from .geometry import ROOT, REPORT, table

LOADS = (250, 1000, 4000, 16000)


def verify_stats(path, row, outcomes):
    stats = ET.parse(path / "stats.xml")
    vehicles = stats.find("vehicles")
    loaded, inserted, running, waiting = (
        int(vehicles.get(k)) for k in ("loaded", "inserted", "running", "waiting")
    )
    if (
        loaded + outcomes["no_path"] != int(row["requested"])
        or inserted + waiting != loaded
        or inserted != running + outcomes["arrived"]
        or running != outcomes["unfinished"]
        or waiting != outcomes["not_inserted"]
        or int(stats.find("teleports").get("total")) != int(row["teleports"])
        or int(stats.find("safety").get("collisions")) != int(row["collisions"])
    ):
        raise ValueError(f"Vehicle balance mismatch at {path}")


def matched(previous, current):
    if not previous.items() <= current.items():
        raise ValueError("Unpaired trips or inconsistent reachability")


def audit_city(folder, rows):
    if sorted(int(x["requested"]) for x in rows) != list(LOADS) or any(
        r["work"] != "inbound" or int(r["seed"]) != 101 or r["city_id"] != folder.name for r in rows
    ):
        raise ValueError("Invalid workload manifest")
    previous, first = {}, None
    data = []
    for r in sorted(rows, key=lambda row: int(row["requested"])):
        row = dict(
            r, unfinished="", not_inserted="", common_points="", on_path_points="", reach_pct=""
        )
        data.append(row)
        if r["status"] in ("unsupported", "error", "conversion_review"):
            continue
        path = folder / f"inbound_{r['requested']}_101"
        pairs, outcomes, utility = verify_cell(path, r)
        verify_stats(path, r, outcomes)
        no_path = {x["id"] for x in read(path / "requests.csv") if x["status"] == "no_path"}
        current = {k: (v, k in no_path) for k, v in pairs.items()}
        matched(previous, current)
        previous = current
        if len(pairs) == 250:
            first = set(pairs)
        reachable = len(pairs) - len(no_path)
        row.update(
            unfinished=outcomes["unfinished"],
            not_inserted=outcomes["not_inserted"],
            reach_pct=100 * reachable / len(pairs),
        )
        if r["status"] == "complete":
            if first:
                row["common_points"] = 100 * math.fsum(utility[k] for k in first) / len(first)
            if reachable:
                row["on_path_points"] = 100 * math.fsum(utility.values()) / reachable
    return data


def profiles(folder, data, cities, static):
    """Do not combine this single-workload summary with other workload scores."""
    output = []
    for city in cities:
        group = sorted((r for r in data if r["city_id"] == city), key=lambda r: int(r["requested"]))
        if any(r["status"] != "complete" for r in group):
            continue
        row = dict(city_id=city, static_d=static[city])
        points = []
        for r in group:
            n = int(r["requested"])
            trips = read(folder / city / f"inbound_{n}_101" / "requests.csv")
            d = np.array([float(t["distance"]) for t in trips])
            t = np.array([float(t["elapsed"]) for t in trips])
            if d.min() < 3000 or d.max() >= 6000:
                raise ValueError("Inbound distance stratum mismatch")
            # Even the longest tested budget at 40 km/h is 45 minutes.
            # At 30 km/h with a fourfold allowance it is 48 minutes.
            points.append(
                [
                    utilities(d, t, v, b).mean()
                    for v, b in [(40, 4), (30, 4), (50, 4), (40, 3), (40, 5)]
                ]
            )
            if not math.isclose(points[-1][0], float(r["points"]), abs_tol=1e-7):
                raise ValueError("Profile arithmetic mismatch")
            row[f"points_{n}"] = points[-1][0]
        avg = np.array([1, 2, 2, 1]) @ np.array(points) / 6
        row.update(
            dict(zip(("inbound_only", "reference30", "reference50", "budget3", "budget5"), avg))
        )
        output.append(row)
    if output:
        table(REPORT / "geometry_inbound_profiles.csv", output)
        base = [r["inbound_only"] for r in output]
        for k in ("reference30", "reference50", "budget3", "budget5", "static_d"):
            print(k, round(float(spearmanr(base, [r[k] for r in output]).statistic), 4))
        for n in LOADS:
            print(
                n, "quartiles", np.quantile([r[f"points_{n}"] for r in output], [0.25, 0.5, 0.75])
            )


def audit(folder):
    cities = sorted(
        r["city_id"] for r in read(REPORT / "geometry_cohort.csv") if r["pilot"] == "True"
    )
    if len(cities) != 24:
        raise ValueError("Pilot size mismatch")
    static = {
        r["city_id"]: float(r["road_d"])
        for r in read(REPORT / "geometry_static.csv")
        if r["city_id"] in cities and r["work"] == "inbound"
    }
    data = []
    for city in cities:
        data.extend(audit_city(folder / city, read(folder / city / "coverage.csv")))
    table(REPORT / "geometry_inbound.csv", data)
    profiles(folder, data, cities, static)
    print(Counter(r["status"] for r in data))
    good = {
        city
        for city in cities
        if all(r["status"] == "complete" for r in data if r["city_id"] == city)
    }
    scores = {}
    for n in LOADS:
        g = [r for r in data if int(r["requested"]) == n and r["city_id"] in good]
        if not g:
            continue
        scores[n] = np.array([float(r["common_points"]) for r in g])
        print(
            n,
            len(g),
            {
                k: sum(int(r[k]) for r in g)
                for k in ("no_path", "arrived", "unfinished", "not_inserted")
            },
            "median common",
            round(float(np.median(scores[n])), 3),
            "median full",
            round(float(np.median([float(r["points"]) for r in g])), 3),
            "static rank",
            round(
                float(
                    spearmanr(
                        [static[r["city_id"]] for r in g], [float(r["points"]) for r in g]
                    ).statistic
                ),
                3,
            ),
        )
    if scores:
        change = scores[250] - scores[16000]
        print("median matched drop", np.median(change), "at least ten points", sum(change >= 10))


if __name__ == "__main__":
    audit(ROOT / "high_inbound")
