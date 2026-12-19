"""Read-only snapshot of published V2 cells, independent of the acquisition scorer."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .ann_v2_bundle import PROTOCOL, dump, sha
from .campaign_v2 import BASE, ROOT, name, locate, panel, validate_files
from .plan_inbound_v2 import design, read, SPLIT, verify


def require(value, message):
    if not value:
        raise ValueError(message)


def reconstruct(folder, load):
    """Compute service directly from scheduled requests and SUMO arrival times."""
    with (folder / "requests.csv").open(encoding="utf-8-sig", newline="") as f:
        requests = {r["id"]: r for r in csv.DictReader(f)}
    require(len(requests) == load, "request count")
    counts = Counter()
    credits = []
    for trip in ET.parse(folder / "trips.xml").iter("tripinfo"):
        row = requests.pop(trip.attrib["id"])
        require(row["status"] == "pending", "unreachable trip inserted")
        start = float(row["scheduled"])
        depart = float(trip.attrib["depart"])
        finish = float(trip.attrib["arrival"])
        require(depart == -1 or start <= depart < 7200, "departure")
        if finish == -1:
            counts["waiting" if depart == -1 else "running"] += 1
        else:
            require(0 <= depart <= finish <= 7200, "arrival")
            reference = float(row["distance"]) * 0.09
            credits.append(min(1.0, max(0.0, (4.0 - (finish - start) / reference) / 3.0)))
    require(all(r["status"] == "no_path" for r in requests.values()), "missing trip")
    return dict(
        points=100 * math.fsum(credits) / load,
        arrived=len(credits),
        waiting=counts["waiting"],
        running=counts["running"],
        no_path=len(requests),
        backlog=(counts["waiting"] + counts["running"]) / load,
    )


def verify_cell(folder, cell, inherited):
    item = json.loads((folder / "verified.json").read_bytes())
    rec = item["record"]
    require(
        item["protocol"] == PROTOCOL
        and item["cell"] == cell
        and item["inherited"] == inherited
        and all(rec[k] == v for k, v in cell.items()),
        "identity",
    )
    source = locate(cell) if inherited else folder
    validate_files(source, item["hashes"])
    result = reconstruct(source, cell["load"])
    error = abs(result.pop("points") - rec["points"])
    require(error <= 1e-7 and all(rec[k] == v for k, v in result.items()), "score or counts")
    profile = item["profile"]
    require(
        [r["begin"] for r in profile] == list(range(0, 7200, 300))
        and sum(r["arrivals"] for r in profile) == rec["arrived"]
        and sum(r["departures"] for r in profile) == rec["arrived"] + rec["running"],
        "link totals",
    )
    steps = ET.parse(source / "summary.xml").findall("step")
    require(
        [float(s.get("time")) for s in steps] == list(range(0, 7200, 60))
        and not any(int(s.get(k)) for s in steps for k in ("teleports", "collisions", "discarded")),
        "invalid summary",
    )
    remaining = result["running"] + result["waiting"]
    active = [int(s.get("running")) + int(s.get("waiting")) for s in steps[90:]]
    flat = remaining > 0 and all(n == remaining for n in active)
    stopped = all(
        int(s.get("running")) == int(s.get("halting")) > 0 and float(s.get("meanSpeed")) == 0
        for s in steps[90:]
    )
    require(
        rec["active_7200"] == remaining
        and rec["flat"] == flat
        and rec["standstill"] == (flat and stopped),
        "standstill",
    )
    return dict(**rec, error=error, inherited=inherited, digest=sha(folder / "verified.json"))


def snapshot(out):
    require(sha(BASE / "design.json") == PROTOCOL, "protocol")
    planned = list(design(read(SPLIT)))
    verify(planned)
    require(planned == json.loads((BASE / "design.json").read_bytes())["cells"], "design")
    jobs = {name(c): c for c in planned}
    prior = {name(c) for c in panel()}
    # Read completion markers before listing cells. Never include temporary attempts.
    complete = {p.parent.name: json.loads(p.read_bytes()) for p in BASE.glob("*/complete.json")}
    published = {
        f.parent.relative_to(BASE).as_posix()
        for f in BASE.glob("*/*/verified.json")
        if not f.parent.name.startswith("attempt-")
    }
    require(published <= jobs.keys(), "unknown published run")
    totals = Counter(c["city_id"] for c in planned)
    ready = Counter(jobs[k]["city_id"] for k in published)
    for city, marker in complete.items():
        require(
            ready[city] == totals[city]
            and marker == dict(protocol=PROTOCOL, verified=totals[city]),
            "incomplete marker " + city,
        )
    records, errors = [], {}
    for i, key in enumerate(sorted(published), 1):
        try:
            records.append(verify_cell(BASE / key, jobs[key], key in prior))
        except (OSError, KeyError, ValueError, ET.ParseError, ZeroDivisionError) as error:
            errors[key] = str(error)
        if i % 250 == 0:
            print(i, len(errors), list(errors.items())[:1], flush=True)
    result = dict(
        protocol=PROTOCOL,
        planned=len(jobs),
        published=len(published),
        complete=sorted(complete),
        errors=errors,
        records=records,
    )
    dump(out, result)
    print("checked", len(records), "errors", len(errors), "complete maps", len(complete))
    require(not errors, str(list(errors.items())[:3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "inbound_audit.json")
    args = parser.parse_args()
    snapshot(args.out)
