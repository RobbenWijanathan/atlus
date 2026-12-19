"""Validate the frozen E2 pairs and export paired differences and GIS results."""

import argparse
import json
from pathlib import Path
import statistics as stats
import xml.etree.ElementTree as ET

import sumolib

from atlus.data import file_hash, write_json
from .coordination import LOADS, SEEDS, paired_interval, read_csv, write_table
from .corridor import approaches, gate_features


def outcomes(folder, requests, seed, network):
    result = json.loads((folder / "result.json").read_text())
    config = ET.parse(folder / "run.sumocfg")
    if (
        not result["passed"]
        or result["incidents"]
        or result["execution"]["warnings"]
        or config.find(".//seed").get("value") != str(seed)
        or Path(config.find(".//net-file").get("value")) != network.resolve()
        or config.find(".//route-files").get("value") != "../traffic.rou.xml"
    ):
        raise ValueError(f"Invalid arm {folder}")
    arrivals = {
        t.get("id"): float(t.get("arrival"))
        for t in ET.parse(folder / "trips.xml").findall("tripinfo")
    }
    if len(arrivals) != len(requests) or set(arrivals) != {r["id"] for r in requests}:
        raise ValueError("Trip identity mismatch")
    sample = [r for r in requests if 900 <= int(r["scheduled"]) < 4500]

    def elapsed(group):
        return stats.mean(arrivals[r["id"]] - int(r["scheduled"]) for r in group)

    if elapsed(sample) != result["seconds"]:
        raise ValueError("Score mismatch")
    values = dict(
        seconds=result["seconds"],
        p95=result["p95_seconds"],
        peak=result["peak_stopped"],
        throughput=result["throughput"],
        side=elapsed(r for r in sample if r["origin"] not in "NS"),
    )
    for key in ("SN", "NS"):
        values[key] = elapsed(r for r in sample if r["origin"] + r["destination"] == key)
    for gate in sorted({r["origin"] for r in sample}):
        values[gate] = elapsed(r for r in sample if r["origin"] == gate)
    for r in read_csv(folder / "queues.csv"):
        values["queue_" + r["approach"]] = float(r["mean_stopped"])
    return values, result["boundary_stop_seconds"]


def compare(out, ref, s2):
    frozen = json.loads((out / "frozen.json").read_text())
    for path, digest in frozen["inputs"].items():
        if file_hash(path) != digest:
            raise ValueError("Frozen input drift " + path)
    base = ref / "N1/base.net.xml"
    rows, summary, boundary = [], [], {}
    for load in LOADS:
        group = []
        for seed in SEEDS:
            key = f"{load}/{seed}"
            folder = out / key
            for name, digest in frozen["pairs"][key].items():
                if file_hash(folder / name) != digest:
                    raise ValueError("Demand changed")
            configs = []
            for arm in ("base", "shift"):
                config = ET.parse(folder / arm / "run.sumocfg")
                config.find(".//net-file").set("value", "paired")
                configs.append(ET.tostring(config.getroot()))
            if configs[0] != configs[1]:
                raise ValueError("Different settings between arms")
            if file_hash(folder / "base/loops.add.xml") != file_hash(
                folder / "shift/loops.add.xml"
            ):
                raise ValueError("Detector mismatch")
            requests = read_csv(folder / "requests.csv")
            a, left = outcomes(folder / "base", requests, seed, base)
            b, right = outcomes(folder / "shift", requests, seed, out / "offset.net.xml")
            if left or right:
                boundary[key] = [left, right]
            if seed == 101 and file_hash(folder / "base/ledger.csv") != file_hash(
                s2 / str(load) / "N1/ledger.csv"
            ):
                raise ValueError("Reference replay differs")
            for name in a:
                rows.append(
                    dict(
                        load=load,
                        seed=seed,
                        metric=name,
                        base=a[name],
                        shift=b[name],
                        base_minus_shift=a[name] - b[name],
                    )
                )
            group.append((a, b))
        for name in group[0][0]:
            diffs = [a[name] - b[name] for a, b in group]
            mean, low, high = paired_interval(diffs)
            summary.append(
                dict(
                    load=load,
                    metric=name,
                    baseline=stats.mean(a[name] for a, b in group),
                    changed=stats.mean(b[name] for a, b in group),
                    difference=mean,
                    lower=low,
                    upper=high,
                    positive=sum(x > 0 for x in diffs),
                )
            )
    write_table(out / "pairs.csv", rows)
    write_table(out / "summary.csv", summary)
    write_json(out / "boundary.json", boundary)
    print("Boundary alerts", boundary)
    graph = sumolib.net.readNet(str(base))
    m = json.loads((s2 / "manifest.json").read_text())
    site = json.loads((ref / "manifest.json").read_text())["site"]
    lanes = approaches(site, graph, m["paths"])
    for load in LOADS:
        values = {r["metric"]: r["difference"] for r in summary if r["load"] == load}
        features = gate_features(m["config"], graph)
        features["features"] = [f for f in features["features"] if f["properties"]["role"] == "in"]
        for f in features["features"]:
            f["properties"]["seconds_saved"] = values[f["properties"]["gate"]]
        for edge, approach in sorted({(lane.rsplit("_", 1)[0], a) for lane, a in lanes.items()}):
            coords = [
                graph.convertXY2LonLat(*p)
                for p in graph.getEdge(edge).getShape(includeJunctions=True)
            ]
            features["features"].append(
                dict(
                    type="Feature",
                    geometry=dict(type="LineString", coordinates=coords),
                    properties=dict(
                        edge=edge,
                        approach=approach,
                        role="approach",
                        fewer_stopped=values["queue_" + approach],
                    ),
                )
            )
        write_json(out / f"impact_{load}.geojson", features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--output", "--reference", "--baseline"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    compare(args.output, args.reference, args.baseline)
