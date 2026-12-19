"""Controlled passenger-car runs on the catalog's major roads only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from atlus.data import file_hash, write_json
from .experiment import run
from .tiles import ROOT, catalog, bounds

LEFT = set(
    "Australia|Bangladesh|Cyprus|Hong Kong (China)|India|Indonesia|Ireland|Japan|Kenya|Malaysia|Namibia|Nepal|New Zealand|Pakistan|Singapore|South Africa|Sri Lanka|Thailand|United Kingdom".split(
        "|"
    )
)
DEFAULT = {"motorway": 100, "trunk": 80, "primary": 60, "secondary": 50}
COMMON = ["--xml-validation", "never"]


def speed(tag, road):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(mph|km/h|kph)?", tag.strip().lower())
    if match:
        kmh = float(match[1]) * (1.609344 if match[2] == "mph" else 1)
        if 0 < kmh <= 160:
            return kmh / 3.6, False
    return DEFAULT.get(road, 40) / 3.6, True


def plain(folder, row):
    data = (Path("dataset") / row["graph_path"]).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != row["graph_sha256"]:
        raise ValueError("Graph checksum mismatch")
    root = ET.fromstring(data)
    keys = {k.get("id"): k.get("attr.name") for k in root.findall("{*}key")}
    graph = root.find("{*}graph")
    west, south, east, north = bounds(row)
    scale = 111320 * math.cos(math.radians((south + north) / 2))

    def xy(x, y):
        return f"{(float(x) - west) * scale:.2f}", f"{(float(y) - south) * 111320:.2f}"

    nodes, edges = ET.Element("nodes"), ET.Element("edges")
    fallback = inferred = signals = 0
    for n in graph.findall("{*}node"):
        a = {keys[d.get("key")]: d.text for d in n}
        x, y = xy(a["x"], a["y"])
        node = ET.SubElement(nodes, "node", id=n.get("id"), x=x, y=y)
        if a.get("highway") == "traffic_signals":
            node.set("type", "traffic_light")
            signals += 1
    for i, e in enumerate(graph.findall("{*}edge")):
        u, v = e.get("source"), e.get("target")
        a = {keys[d.get("key")]: d.text for d in e}
        if u == v or a.get("access") in ("no", "private") or float(a["length"]) <= 0:
            continue
        road = a.get("highway", "")
        limit, assumed = speed(a.get("maxspeed", ""), road)
        fallback += assumed
        lanes = a.get("lanes", "")
        valid = lanes.isdigit() and 1 <= int(lanes) <= 16
        inferred += not valid
        count = max(1, int(lanes) // (1 if a.get("oneway") == "True" else 2)) if valid else 1
        edge = ET.SubElement(
            edges,
            "edge",
            {
                "id": f"e{i}",
                "from": u,
                "to": v,
                "speed": f"{limit:.4f}",
                "numLanes": str(count),
                "length": a["length"],
                "priority": str(DEFAULT.get(road, 40)),
                "allow": "passenger",
            },
        )
        if "geometry" in a:
            coords = re.findall(r"(-?[\d.]+) (-?[\d.]+)", a["geometry"])
            if len(coords) >= 2:
                edge.set("shape", " ".join(",".join(xy(*p)) for p in coords))
    ET.ElementTree(nodes).write(folder / "nodes.nod.xml")
    ET.ElementTree(edges).write(folder / "edges.edg.xml")
    return dict(
        edges=len(edges), speed_defaults=fallback, lane_defaults=inferred, signal_tags=signals
    )


def simulate(folder, row, requests, manifest, streets=None):
    city = row["city_id"]
    path = requests / (city + ".csv")
    if file_hash(path) != manifest["files"][city]:
        raise ValueError("Request checksum mismatch")
    with path.open(encoding="utf-8-sig") as f:
        trips = {r["request_id"]: r for r in csv.DictReader(f)}
    if len(trips) != manifest["trips_per_city"]:
        raise ValueError("Missing or duplicate requests")
    if streets:
        from .matching import match

        source = streets / city / "roads.osm"
        stats = dict(osm_sha256=file_hash(source))
        inputs = [
            "--osm-files",
            str(source.resolve()),
            "--keep-edges.by-vclass",
            "passenger",
            "--osm.turn-lanes",
            "--tls.guess-signals",
            "--output.original-names",
        ]
    else:
        stats = plain(folder, row)
        inputs = ["-n", "nodes.nod.xml", "-e", "edges.edg.xml"]
    logs = [
        run(
            folder,
            "netconvert",
            [
                *inputs,
                "-o",
                "base.net.xml",
                "--lefthand",
                str(row["country"] in LEFT).lower(),
                "--no-turnarounds.except-deadend",
                *COMMON,
            ],
            timeout=900,
        )
    ]
    endpoints = (
        match(folder, trips)
        if streets
        else {k: (t["from_osm_node"], t["to_osm_node"]) for k, t in trips.items()}
    )
    if streets:
        stats["matched"] = len(endpoints)
    routes = ET.Element("routes")
    for key, (u, v) in endpoints.items():
        t = trips[key]
        ET.SubElement(
            routes,
            "trip",
            id=key,
            depart=t["scheduled_s"],
            departLane="best",
            fromJunction=u,
            toJunction=v,
        )
    ET.ElementTree(routes).write(folder / "trips.xml")
    logs.append(
        run(
            folder,
            "duarouter",
            [
                "-n",
                "base.net.xml",
                "-r",
                "trips.xml",
                "-o",
                "assigned.rou.xml",
                "--junction-taz",
                "--ignore-errors",
                "--no-step-log",
                "--seed",
                str(manifest["seed"]),
                *COMMON,
            ],
            timeout=900,
        )
    )
    links = {}
    for _, e in ET.iterparse(folder / "base.net.xml"):
        if e.tag == "edge" and e.get("from"):
            links[e.get("id")] = (e.get("from"), e.get("to"))
        e.clear()
    assigned = {}
    for vehicle in ET.parse(folder / "assigned.rou.xml").findall("vehicle"):
        key = vehicle.get("id")
        route = vehicle.find("route").get("edges").split()
        if (links[route[0]][0], links[route[-1]][1]) != endpoints[key] or key in assigned:
            raise ValueError(f"Route endpoint or duplicate error {key}")
        assigned[key] = route
    logs.append(
        run(
            folder,
            "sumo",
            [
                "-n",
                "base.net.xml",
                "-r",
                "assigned.rou.xml",
                "--end",
                str(manifest["duration_s"] + 3600),
                "--time-to-teleport",
                "-1",
                "--no-step-log",
                "--tripinfo-output",
                "info.xml",
                "--tripinfo-output.write-unfinished",
                "--statistic-output",
                "stats.xml",
                "--seed",
                str(manifest["seed"]),
                *COMMON,
            ],
            timeout=900,
        )
    )
    stats_xml = ET.parse(folder / "stats.xml")
    teleports = int(stats_xml.find("teleports").get("total"))
    collisions = int(stats_xml.find("safety").get("collisions"))
    arrived = {}
    for entry in ET.parse(folder / "info.xml").findall("tripinfo"):
        key = entry.get("id")
        if key not in assigned or key in arrived:
            raise ValueError("Unexpected trip")
        if float(entry.get("arrival")) >= 0 and not entry.get("vaporized"):
            arrived[key] = entry
    with (folder / "exceptions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["request_id", "reason"])
        for key in trips.keys() - arrived.keys():
            writer.writerow(
                [
                    key,
                    "unfinished"
                    if key in assigned
                    else "unrouted"
                    if key in endpoints
                    else "unmatched",
                ]
            )
    clean = len(arrived) == len(trips) and not teleports and not collisions
    elapsed = sum(
        float(v.get("arrival")) - float(trips[k]["scheduled_s"]) for k, v in arrived.items()
    )
    distance = sum(float(v.get("routeLength")) for v in arrived.values())
    write_json(folder / "commands.json", logs)
    return dict(
        city_id=city,
        status="clean" if clean else "review",
        requested=len(trips),
        routed=len(assigned),
        arrived=len(arrived),
        teleports=teleports,
        collisions=collisions,
        mean_seconds=round(elapsed / len(trips), 3) if clean else None,
        speed_kmh=round(3.6 * distance / elapsed, 3) if clean else None,
        sumo_s=logs[-1]["seconds"],
        **stats,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--requests", type=Path, default=ROOT / "requests")
    p.add_argument("--output", type=Path, default=ROOT / "major")
    p.add_argument("--streets", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cities", nargs="+")
    args = p.parse_args()
    rows = [r for r in catalog() if not args.cities or r["city_id"] in args.cities]
    if args.cities and len(rows) != len(set(args.cities)):
        p.error("Unknown city")
    manifest = json.loads((args.requests / "manifest.json").read_text())
    if args.streets and args.output == ROOT / "major":
        p.error("Specify a separate output for street runs")
    args.output.mkdir(parents=True, exist_ok=False)

    def job(row):
        folder = args.output / row["city_id"]
        folder.mkdir()
        if args.streets and not (args.streets / row["city_id"] / "roads.osm").exists():
            return dict(city_id=row["city_id"], status="no_extract")
        try:
            result = simulate(folder, row, args.requests, manifest, args.streets)
        except Exception as exc:
            result = dict(city_id=row["city_id"], status="error", error=str(exc))
        write_json(folder / "result.json", result)
        return result

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(job, rows))
    with (args.output / "coverage.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader()
        writer.writerows(results)
    errors = [r for r in results if r["status"] == "error"]
    print(len(results), "cities,", len(errors), "errors", errors[:1])
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
