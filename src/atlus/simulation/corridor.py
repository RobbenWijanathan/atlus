"""S2 synthetic passenger traffic on the seven Kingsland Road gates."""

import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import random
import statistics
import xml.etree.ElementTree as ET

import sumolib

from atlus.data import file_hash, write_json
from .demand import score
from .experiment import run


def allocate(total, shares):
    """Largest remainders, with stable ID tie breaks."""
    if (
        total < 0
        or sum(shares.values()) != 100
        or any(not isinstance(v, int) or v < 0 for v in shares.values())
    ):
        raise ValueError("Expected nonnegative integer percentages summing to 100")
    counts = {k: total * v // 100 for k, v in shares.items()}
    order = sorted(shares, key=lambda k: (-(total * shares[k] % 100), k))
    for k in order[: total - sum(counts.values())]:
        counts[k] += 1
    return counts


def generate(cfg, load, seed):
    if (
        load not in cfg["loads"]
        or len(cfg["profile_percent"]) != 6
        or set(cfg["gates"]) != set(cfg["per_quarter"])
        or set(cfg["gates"]) != set(cfg["destinations"])
    ):
        raise ValueError("Inconsistent demand configuration")
    rng = random.Random(seed)
    rows = []
    for interval, pct in enumerate(cfg["profile_percent"]):
        for origin, base in sorted(cfg["per_quarter"].items()):
            count = (base * pct * load + 5000) // 10000
            counts = allocate(count, cfg["destinations"][origin])
            for dest, volume in sorted(counts.items()):
                for _ in range(volume):
                    rows.append(
                        dict(
                            id=f"v{len(rows)}",
                            origin=origin,
                            destination=dest,
                            scheduled=interval * 900 + rng.randrange(900),
                        )
                    )
    mix = allocate(len(rows), {k: v["percent"] for k, v in cfg["types"].items()})
    fleet = [k for k in sorted(mix) for _ in range(mix[k])]
    rng.shuffle(fleet)
    for row, kind in zip(rows, fleet, strict=True):
        row["type"] = kind
    return sorted(rows, key=lambda row: row["scheduled"])


def reverse(key):
    return key[1:] if key.startswith("-") else "-" + key


def routing(cfg, net):
    paths = {}
    for origin, destinations in cfg["destinations"].items():
        for dest in destinations:
            a, b = cfg["gates"][origin], reverse(cfg["gates"][dest])
            path, _ = net.getFastestPath(net.getEdge(a), net.getEdge(b), vClass="passenger")
            if not path:
                raise ValueError(f"No path {origin} to {dest}")
            paths[origin + dest] = [e.getID() for e in path]
    return paths


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, trips, incidents):
    report = score(rows, trips, incidents)
    actual = {t["id"]: t for t in trips}
    ledger = []
    for r in rows:
        t = actual.get(r["id"], {})
        start, end = float(t.get("depart", -1)), float(t.get("arrival", -1))
        status = (
            "removed"
            if t.get("vaporized")
            else "uninserted"
            if start < 0
            else "running"
            if end < 0
            else "arrived"
        )
        ledger.append(
            dict(
                r,
                status=status,
                entry_delay=start - r["scheduled"] if start >= 0 else None,
                elapsed=end - r["scheduled"] if status == "arrived" else None,
            )
        )
    measured = [r for r in ledger if 900 <= r["scheduled"] < 4500]
    report["statuses"] = dict(Counter(r["status"] for r in ledger))
    if report["passed"]:
        report["p95_seconds"] = sorted(r["elapsed"] for r in measured)[
            math.ceil(0.95 * len(measured)) - 1
        ]
        report["mean_entry_wait"] = statistics.mean(r["entry_delay"] for r in measured)
    return report, ledger


def movement_table(site, rows, paths):
    counts = Counter((row["scheduled"] // 900, row["origin"] + row["destination"]) for row in rows)
    movements = {
        (m["from"], m["to"]): m["junction"] for m in site["movements"] if not m["restriction"]
    }
    totals = Counter()
    for (interval, key), count in counts.items():
        path = paths[key]
        for pair in zip(path, path[1:]):
            if pair in movements:
                totals[interval, pair] += count
    if {pair for _, pair in totals} != set(movements):
        raise ValueError("Not all permitted movements receive demand")
    return [
        dict(
            departure_interval=i,
            junction=movements[pair],
            incoming=pair[0],
            outgoing=pair[1],
            requested=totals[i, pair],
        )
        for pair in sorted(movements)
        for i in range(6)
    ]


def gate_features(cfg, net):
    features = []
    for gate, key in cfg["gates"].items():
        for edge, role in [(net.getEdge(key), "in"), (net.getEdge(reverse(key)), "out")]:
            points = [net.convertXY2LonLat(*p) for p in edge.getShape()]
            features.append(
                dict(
                    type="Feature",
                    geometry=dict(type="LineString", coordinates=points),
                    properties=dict(
                        gate=gate,
                        role=role,
                        street=edge.getName(),
                        edge=edge.getID(),
                        length_m=edge.getLength(),
                    ),
                )
            )
    return dict(type="FeatureCollection", features=features)


def prepare(output, cfg, rows, paths):
    write_table(output / "requests.csv", rows)
    root = ET.Element("routes")
    for name, kind in cfg["types"].items():
        ET.SubElement(root, "vType", id=name, vClass="passenger", length=str(kind["length"]))
    for key, path in sorted(paths.items()):
        ET.SubElement(root, "route", id=key, edges=" ".join(path))
    for r in rows:
        ET.SubElement(
            root,
            "vehicle",
            id=r["id"],
            type=r["type"],
            depart=str(r["scheduled"]),
            route=r["origin"] + r["destination"],
            departLane="best",
        )
    ET.ElementTree(root).write(output / "traffic.rou.xml")


def approaches(site, net, paths):
    """Group all approach fragments back to the preceding target junction or gate."""
    target = set(site["junctions"])
    allowed = {(m["from"], m["to"]) for m in site["movements"] if not m["restriction"]}
    seen, lanes = set(), {}
    for path in paths.values():
        segment = []
        for a, b in zip(path, path[1:]):
            edge = net.getEdge(a)
            segment.append(edge)
            if edge.getToNode().getID() not in target:
                continue
            seen.add((a, b))
            for part in segment:
                for lane in part.getLanes():
                    if lanes.setdefault(lane.getID(), a) != a:
                        raise ValueError("Ambiguous approach")
            segment = []
    if seen != allowed:
        raise ValueError(f"Unexpected movement coverage {seen ^ allowed}")
    return lanes


def stopped(folder, lanes, cfg):
    """One-second stopped vehicle counts upstream of each junction, excluding internal links."""
    gates = {value: key for key, value in cfg["gates"].items()}
    peaks, total, boundary = Counter(), Counter(), Counter()
    steps = 0
    with gzip.open(folder / "positions.xml.gz") as stream:
        for _, step in ET.iterparse(stream):
            if step.tag != "timestep":
                continue
            if 900 <= float(step.get("time")) < 4500:
                steps += 1
                counts, touched = Counter(), set()
                for v in step:
                    lane = v.get("lane")
                    if lane not in lanes or float(v.get("speed")) > 0.1:
                        continue
                    counts[lanes[lane]] += 1
                    edge = lane.rsplit("_", 1)[0]
                    if edge in gates and float(v.get("pos")) <= 10:
                        touched.add(gates[edge])
                peaks |= counts
                total.update(counts)
                boundary.update(touched)
            step.clear()
    if steps != 3600:
        raise ValueError(f"Incomplete position coverage {steps}")
    write_table(
        folder / "queues.csv",
        [
            dict(approach=a, peak_stopped=peaks[a], mean_stopped=total[a] / steps)
            for a in sorted(set(lanes.values()))
        ],
    )
    return dict(boundary), max(peaks.values(), default=0)


def simulate(folder, network, cfg, lanes, seed, rows):
    folder.mkdir()
    net = sumolib.net.readNet(str(network))
    detectors = ET.Element("additional")
    for gate, edge in cfg["gates"].items():
        for i, lane in enumerate(net.getEdge(reverse(edge)).getLanes()):
            ET.SubElement(
                detectors,
                "inductionLoop",
                id=f"{gate}_{i}",
                lane=lane.getID(),
                pos="1",
                period="900",
                file="counts.xml",
            )
    ET.ElementTree(detectors).write(folder / "loops.add.xml")
    config = ET.Element("configuration")
    inputs = ET.SubElement(config, "input")
    for tag, value in [
        ("net-file", str(network.resolve())),
        ("route-files", "../traffic.rou.xml"),
        ("additional-files", "loops.add.xml"),
    ]:
        ET.SubElement(inputs, tag, value=value)
    ET.SubElement(ET.SubElement(config, "time"), "end", value="6300")
    ET.SubElement(ET.SubElement(config, "random_number"), "seed", value=str(seed))
    ET.ElementTree(config).write(folder / "run.sumocfg")
    execution = run(
        folder,
        "sumo",
        [
            "-c",
            "run.sumocfg",
            "--no-step-log",
            "--xml-validation",
            "never",
            "--tripinfo-output",
            "trips.xml",
            "--tripinfo-output.write-unfinished",
            "--statistic-output",
            "stats.xml",
            "--fcd-output",
            "positions.xml.gz",
            "--fcd-output.attributes",
            "id,lane,pos,speed",
        ],
    )
    stats = ET.parse(folder / "stats.xml")
    collisions = int(stats.find("safety").get("collisions"))
    teleports = int(stats.find("teleports").get("total"))
    trips = [t.attrib for t in ET.parse(folder / "trips.xml").findall("tripinfo")]
    report, ledger = summarize(rows, trips, collisions + teleports)
    write_table(folder / "ledger.csv", ledger)
    counts, hour = Counter(), Counter()
    for interval in ET.parse(folder / "counts.xml").findall("interval"):
        gate = interval.get("id").split("_")[0]
        count = int(interval.get("nVehContrib"))
        counts[gate] += count
        if 900 <= float(interval.get("begin")) < 4500:
            hour[gate] += count
    boundary, peak = stopped(folder, lanes, cfg)
    report.update(
        execution=execution,
        delayed_entries=dict(Counter(r["origin"] for r in ledger if (r["entry_delay"] or 0) > 0)),
        teleports=teleports,
        collisions=collisions,
        boundary_stop_seconds=boundary,
        peak_stopped=peak,
        exit_counts=dict(counts),
        hourly_exits=dict(hour),
        throughput=sum(hour.values()),
    )
    report["passed"] &= counts == Counter(r["destination"] for r in rows)
    write_json(folder / "result.json", report)
    print(
        folder.name,
        report["passed"],
        report["seconds"],
        report["throughput"],
        boundary,
        report["incidents"],
        report["execution"]["warnings"],
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/simulation/kingsland_demand.json")
    )
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    source = args.reference / "manifest.json"
    manifest = json.loads(source.read_text())
    if not manifest["passed"]:
        raise ValueError("Failed E0")
    networks, maps, paths = {}, {}, None
    for arm in ("N0", "N1"):
        key = arm + "/base.net.xml"
        networks[arm] = args.reference / key
        if file_hash(networks[arm]) != manifest["outputs"][key]:
            raise ValueError("Reference network changed")
        net = sumolib.net.readNet(str(networks[arm]))
        current = routing(cfg, net)
        if paths is not None and current != paths:
            raise ValueError("Different routes between maps")
        paths = current
        maps[arm] = approaches(manifest["site"], net, paths)
    args.output.mkdir(parents=True)
    write_json(args.output / "gates.geojson", gate_features(cfg, net))
    summary = dict(
        seed=args.seed,
        reference=file_hash(source),
        sources={p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
        config=cfg,
        paths=paths,
        results={},
    )
    for load in cfg["loads"]:
        folder = args.output / str(load)
        folder.mkdir()
        rows = generate(cfg, load, args.seed)
        write_table(folder / "turns.csv", movement_table(manifest["site"], rows, paths))
        prepare(folder, cfg, rows, paths)
        print(load, len(rows), flush=True)
        result = {
            arm: simulate(folder / arm, file, cfg, maps[arm], args.seed, rows)
            for arm, file in networks.items()
        }
        summary["results"][load] = dict(
            arms=result,
            requests=file_hash(folder / "requests.csv"),
            routes=file_hash(folder / "traffic.rou.xml"),
        )
        write_json(args.output / "manifest.json", summary)
    if not all(a["passed"] for r in summary["results"].values() for a in r["arms"].values()):
        raise SystemExit("Invalid S2 runs. Check the ledger, counts and logs.")


if __name__ == "__main__":
    main()
