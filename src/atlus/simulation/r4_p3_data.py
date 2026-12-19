"""Fail-closed development release. Separate model inputs, identities and outcomes."""

from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import csv
import io
import json
import math
import xml.etree.ElementTree as ET
import zipfile
import numpy as np

from .r4_p3 import (
    ROOT,
    REPORT,
    graph,
    policy,
    effective,
    design,
    identity,
    load,
    digest,
    sha,
    version,
    table,
    dump,
    signal_ids,
    sample,
    Domain,
    horizon,
)
from .r4_p3_controls import check_inheritance
from .net_v2 import audit_network
from .r4_verify import replay
from .plan_inbound_v2 import read
from tempfile import TemporaryDirectory

DEST = REPORT / "r4_p3_data"


def group(name):
    if name.startswith("irregular"):
        return "jittered_grid"
    return "branch" if name == "branch" else "regular_grid"


@lru_cache(None)
def master(km, seed, workload="inbound", size=2000):
    return sample(Domain.square(km), workload, seed, size)


def check_raw(z, rows, expected):
    stats = ET.fromstring(z.read("stats.xml"))
    if (
        int(stats.find("teleports").get("total"))
        or int(stats.find("safety").get("collisions"))
        or float(stats.find("performance").get("end")) != expected
    ):
        raise ValueError("Invalid statistics")
    routed = {r["id"]: r for r in rows if r["status"] in ("arrived", "unfinished", "not_inserted")}
    drivers = ET.fromstring(z.read("drivers.xml")).findall("vehicle")
    if len(drivers) != len(routed) or {v.get("id") for v in drivers} != routed.keys():
        raise ValueError("Driver identity")
    for vehicle in drivers:
        row = routed[vehicle.get("id")]
        if float(vehicle.get("speedFactor")) != float(row["speed_factor"]) or int(
            vehicle.get("depart")
        ) != int(row["scheduled"]):
            raise ValueError("Driver drift")
    for trip in ET.fromstring(z.read("trips.xml")).findall("tripinfo"):
        row = routed.pop(trip.get("id"), None)
        if row is None or any(float(row[k]) != float(trip.get(k)) for k in ("depart", "arrival")):
            raise ValueError("Timing drift")
        state = (
            "arrived"
            if float(row["arrival"]) >= 0
            else ("unfinished" if float(row["depart"]) >= 0 else "not_inserted")
        )
        if state != row["status"]:
            raise ValueError("Incorrect endpoint status")
    if routed:
        raise ValueError("Missing vehicle")


def measures(rows):
    n = len(rows)
    if n < 125:
        raise ValueError("Incomplete reference prefix")
    counts = Counter(r["status"] for r in rows)
    if set(counts) - {
        "arrived",
        "unfinished",
        "not_inserted",
        "unsnappable",
        "coincident",
        "no_path",
    }:
        raise ValueError("Unknown outcome")
    access = n - counts["unsnappable"]
    routed = access - counts["no_path"] - counts["coincident"]
    arrived = counts["arrived"]
    elapsed = np.array(
        [
            float(r["arrival"]) - int(r["scheduled"]) if r["status"] == "arrived" else np.inf
            for r in rows
        ]
    )
    distance = np.array([float(r["distance"]) for r in rows])
    road = 100 * np.clip((4 - elapsed / (distance * 0.09)) / 3, 0, 1)
    service = np.array([float(r["u4"]) for r in rows])
    factors = [
        access / n,
        routed / access if access else None,
        arrived / routed if routed else None,
        service.sum() / arrived if arrived else None,
    ]
    if not math.isclose(math.prod(x or 0 for x in factors), service.mean(), abs_tol=1e-8):
        raise ValueError("Service decomposition")
    return dict(
        access=factors[0],
        reach_given_access=factors[1],
        finish_given_route=factors[2],
        arrival_utility=factors[3],
        points=service.mean(),
        vehicle_points=road.mean(),
        prefix_vehicle=road[:125].mean(),
        prefix_area=service[:125].mean(),
        vehicle_given_route=road.sum() / routed if routed else None,
        direct_km=distance.sum() / 1000,
        walk_loss=(road - service).mean(),
        **{
            k: counts[k]
            for k in (
                "arrived",
                "unfinished",
                "not_inserted",
                "unsnappable",
                "no_path",
                "coincident",
            )
        },
    )


def verify(row, stream_size=2000):
    path = ROOT / (row["key"] + ".zip")
    result = load(path, identity(row))
    if result["warnings"]:
        raise ValueError("Review SUMO warnings")
    manifest = {k: str(v) for k, v in row.items()}
    paired, _, _ = replay(ROOT, dict(manifest, points=result["points"]))
    g, p = graph(row["name"]), policy(row["name"], row["rule"])
    n = row["offered"]
    if n > stream_size:
        raise ValueError("Reference stream shorter than case")
    bank = master(row["km"], row["seed"], row["workload"], stream_size)
    expected = np.column_stack(
        (bank.xy.reshape(-1, 4) / row["km"], bank.scheduled, bank.speeds, bank.strata)
    )
    np.testing.assert_allclose(paired, expected[:n], rtol=0, atol=1e-8)
    if result["horizon"] != horizon(
        sample(Domain.square(row["km"]), row["workload"], row["seed"], n)
    ):
        raise ValueError("Inconsistent horizon")
    with zipfile.ZipFile(path) as z, TemporaryDirectory() as tmp:
        payload = json.loads(z.read("inputs.json"))
        if (
            payload["source"] != version()
            or digest(payload["settings"]) != row["controls"]
            or payload["request"] != identity(row)
        ):
            raise ValueError("Source or treatment drift")
        net = Path(tmp) / "net.xml"
        net.write_bytes(z.read("base.net.xml"))
        if sha(net) != result["network_sha"]:
            raise ValueError("Changed network")
        phases = audit_network(g, p, net)
        if row["name"] == "infill" and row["controls"] == digest(effective("infill", "keep_flat")):
            check_inheritance("infill", "keep_flat", phases)
        elif row["rule"].startswith("keep"):
            check_inheritance(row["name"], row["rule"], phases)
        rows = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
        if Counter(r["status"] for r in rows) != result["counts"]:
            raise ValueError("Status drift")
        check_raw(z, rows, result["horizon"])
        warnings = [
            line
            for line in z.read("netconvert.log").decode().splitlines()
            if line.startswith("Warning:")
        ]
        if any("turning radius" not in line for line in warnings):
            raise ValueError("Unexpected conversion warning")
    values = measures(rows)
    km = sum(a.length for a in g.arcs) / 1000
    return dict(
        key=row["key"],
        **values,
        backlog_4200=result["backlog_4200"],
        backlog_share=result["backlog_share"],
        cleared_share=result["cleared_share"],
        points3=result["utilities"]["3"] / n,
        points5=result["utilities"]["5"] / n,
        pressure=values["direct_km"] / km,
        conversion_warnings=len(warnings),
        horizon=result["horizon"],
        ledger_sha=result["ledger_sha"],
        archive_sha=sha(path),
    )


def main():
    rows = design()
    if [{k: str(v) for k, v in r.items()} for r in rows] != read(REPORT / "r4_p3_plan.csv"):
        raise ValueError("Plan mismatch")
    unique = {}
    for r in rows:
        unique.setdefault(r["key"], r)
    labels = [verify(row) for row in unique.values()]
    inputs, drawings, settings, groups = [], {}, {}, {}
    for key, r in unique.items():
        g = graph(r["name"])
        drawings[g.digest] = asdict(g)
        settings[r["controls"]] = effective(r["name"], r["rule"])
        if groups.setdefault(g.digest, group(r["name"])) != group(r["name"]):
            raise ValueError("Group collision")
        inputs.append(
            dict(
                key=key,
                graph=g.digest,
                controls=r["controls"],
                width_km=r["km"],
                workload=r["workload"],
                offered=r["offered"],
                radius_m=r["radius"],
                density=r["offered"] / r["km"] ** 2,
            )
        )
    aliases = [dict(**r, group=group(r["name"]), role="development") for r in rows]
    DEST.mkdir(parents=True, exist_ok=True)
    table(DEST / "inputs.csv", inputs)
    table(DEST / "labels.csv", labels)
    table(DEST / "lineage.csv", aliases)
    dump(DEST / "graphs.json", drawings)
    dump(DEST / "controls.json", settings)
    files = ("inputs.csv", "labels.csv", "lineage.csv", "graphs.json", "controls.json")
    dump(
        DEST / "manifest.json",
        dict(
            schema="atlus.r4.phase3.v1",
            scope="development_only",
            scenarios=len(rows),
            runs=len(labels),
            offered=sum(i["offered"] for i in inputs),
            groups=len(set(groups.values())),
            drawings=len(drawings),
            source=version(),
            protocol_text_sha=sha(REPORT / "r4_phase3_protocol.md"),
            builder_sha=sha(Path(__file__)),
            files={k: sha(DEST / k) for k in files},
        ),
    )
    print(len(labels), "verified")


if __name__ == "__main__":
    main()
