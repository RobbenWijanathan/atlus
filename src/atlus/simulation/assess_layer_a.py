"""Independently audit Layer A request outcomes, pairing and score arithmetic."""

from collections import Counter, defaultdict
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .geometry import ROOT, REPORT, BANDS, table
from .assess_geometry import read


def verify_cell(folder, row):
    rows = read(folder / "requests.csv")
    count = int(row["requested"])
    if len(rows) != count or len({r["id"] for r in rows}) != count:
        raise ValueError("Lost or duplicate request IDs")
    outcomes = Counter(r["status"] for r in rows)
    if set(outcomes) - {"no_path", "not_inserted", "arrived", "unfinished"}:
        raise ValueError("Unresolved outcome")
    if outcomes["no_path"] != int(row["no_path"]) or outcomes["arrived"] != int(row["arrived"]):
        raise ValueError("Counts disagree")
    arrived = {}
    for v in ET.parse(folder / "trips.xml").findall("tripinfo"):
        if float(v.get("arrival")) >= 0 and not v.get("vaporized"):
            key = v.get("id")
            if key in arrived:
                raise ValueError("Duplicate arrival")
            arrived[key] = float(v.get("arrival"))
    if len(arrived) != outcomes["arrived"]:
        raise ValueError("Trip outputs disagree")
    total = 0
    pair = {}
    for r in rows:
        key = r["id"]
        pair[key] = tuple(
            r[k] for k in ("scheduled", "distance", "edge_from", "edge_to", "from_m", "to_m")
        )
        time = float(r["elapsed"])
        if r["status"] == "arrived":
            seconds = arrived[key] - int(r["scheduled"])
            if seconds < 0 or not math.isclose(time * 60, seconds, abs_tol=1e-7):
                raise ValueError("Incorrect elapsed time")
            baseline = float(r["distance"]) * 3.6 / 40
            total += max(0, min(3 * baseline, 4 * baseline - seconds)) / (3 * baseline)
        elif time != math.inf:
            raise ValueError("Unserved request has elapsed time")
    invalid = int(row["collisions"]) or int(row["teleports"])
    if invalid:
        if row["points"] or row["status"] != "incident":
            raise ValueError("Incident scored")
    elif row["status"] != "complete" or not math.isclose(
        100 * total / count, float(row["points"]), abs_tol=1e-7
    ):
        raise ValueError("Point mismatch")
    return (
        pair,
        outcomes,
        {
            r["id"]: min(1, max(0, (4 - float(r["elapsed"]) / (float(r["distance"]) * 0.0015)) / 3))
            for r in rows
        },
    )


def audit(folder):
    rows = read(folder / "coverage.csv")
    cities = {r["city_id"] for r in read(REPORT / "geometry_cohort.csv") if r["pilot"] == "True"}
    expected = {(city, w, n) for city in cities for w in BANDS for n in (250, 1000)}
    actual = {(r["city_id"], r["work"], int(r["requested"])) for r in rows}
    if (
        len(cities) != 24
        or len(rows) != len(expected)
        or expected != actual
        or any(r["seed"] != "101" for r in rows)
    ):
        raise ValueError("Incomplete two-load pilot")
    groups = defaultdict(dict)
    for row in rows:
        city, w, n = row["city_id"], row["work"], int(row["requested"])
        path = folder / city / f"{w}_{n}_101"
        pair, outcomes, utility = verify_cell(path, row)
        row.update(unfinished=outcomes["unfinished"], not_inserted=outcomes["not_inserted"])
        groups[city, w][n] = (pair, utility, row)
    for g in groups.values():
        light, _, r = g[250]
        heavy, utility, s = g[1000]
        if not light.items() <= heavy.items():
            raise ValueError("Unpaired requests")
        r["common_250_points"] = r["points"]
        s["common_250_points"] = 100 * sum(utility[k] for k in light) / 250 if s["points"] else ""
    table(REPORT / "geometry_pilot.csv", rows)
    print(len(rows), "runs", sum(int(r["requested"]) for r in rows), "requests")
    for n in (250, 1000):
        s = [r for r in rows if int(r["requested"]) == n]
        print(
            n,
            {
                k: sum(int(r[k]) for r in s)
                for k in (
                    "arrived",
                    "no_path",
                    "unfinished",
                    "not_inserted",
                    "collisions",
                    "teleports",
                )
            },
        )
        for w in BANDS:
            scores = [float(r["points"]) for r in s if r["work"] == w and r["points"]]
            print(w, len(scores), round(float(np.median(scores)), 3) if scores else None)


if __name__ == "__main__":
    audit(ROOT / "layer_a_range")
