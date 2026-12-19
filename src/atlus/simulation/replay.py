"""Paired driver-seed replay at the blocked Rostov junctions using the original OD file."""

from collections import Counter
import xml.etree.ElementTree as ET

from .experiment import run
from .geometry import ROOT, REPORT, table, score
from .assess_geometry import read


def queue(folder, route_file, net, seed, rule):
    folder.mkdir()
    run(
        folder,
        "sumo",
        [
            "-n",
            str(net.resolve()),
            "-r",
            str(route_file.resolve()),
            "--seed",
            str(seed),
            "--time-to-teleport",
            "-1",
            "--tripinfo-output",
            "trips.xml",
            "--tripinfo-output.write-unfinished",
            "--statistic-output",
            "stats.xml",
            "--end",
            "7200",
            "--no-step-log",
            "--xml-validation",
            "never",
            "--fcd-output",
            "final.xml",
            "--device.fcd.begin",
            "7199",
        ],
        timeout=600,
    )
    stats = ET.parse(folder / "stats.xml")
    state = ET.parse(folder / "final.xml").findall(".//vehicle")
    return summarize(folder, route_file, rule, seed, stats, state)


def summarize(folder, route_file, rule, seed, stats, state):
    vehicles = stats.find("vehicles")
    requests = read(route_file.parent / "requests.csv")
    arrivals = {
        v.get("id"): float(v.get("arrival"))
        for v in ET.parse(folder / "trips.xml").findall("tripinfo")
        if float(v.get("arrival")) >= 0
    }
    if len(arrivals) + int(vehicles.get("running")) + int(vehicles.get("waiting")) != int(
        vehicles.get("loaded")
    ):
        raise ValueError("Arrival accounting failure")
    times = [(arrivals.get(r["id"], float("inf")) - int(r["scheduled"])) / 60 for r in requests]
    points = score([float(r["distance"]) * 0.0015 for r in requests], times)
    stops = Counter(v.get("lane")[:-2] for v in state if float(v.get("speed")) < 0.1)
    return dict(
        rule=rule,
        seed=seed,
        points=points,
        loaded=int(vehicles.get("loaded")),
        running=int(vehicles.get("running")),
        waiting=int(vehicles.get("waiting")),
        stopped=sum(stops.values()),
        loop_stopped=sum(stops[k] for k in ("e134_0", "e414_0", "e161_1", "e475_1")),
        collisions=int(stats.find("safety").get("collisions")),
        teleports=int(stats.find("teleports").get("total")),
    )


def replay():
    original = ROOT / "layer_a_range" / "rostov_on_don_rostov_na_donu__russia"
    routes = original / "inbound_1000_101" / "routes.xml"
    out = ROOT / "rostov_replay"
    out.mkdir(exist_ok=False)
    net = ET.parse(original / "base.net.xml")
    links = {
        e.get("id"): (e.get("from"), e.get("to")) for e in net.findall("edge") if e.get("from")
    }
    loop = ["e134_0", "e414_0", "e161_1", "e475_1"]
    assert all(links[e][1] == links[loop[(i + 1) % 4]][0] for i, e in enumerate(loop))
    nodes = ET.parse(original / "nodes.xml")
    changed = set()
    for n in nodes.findall("node"):
        if n.get("id") in {links[e][0] for e in loop}:
            n.set("type", "priority")
            changed.add(n.get("id"))
    if len(changed) != 4:
        raise ValueError("Loop mismatch")
    nodes.write(out / "nodes.xml")
    run(
        out,
        "netconvert",
        [
            "-n",
            "nodes.xml",
            "-e",
            str((original / "edges.xml").resolve()),
            "-o",
            "base.net.xml",
            "--precision",
            "5",
            "-x",
            str((original / "connections.xml").resolve()),
            "--xml-validation",
            "never",
        ],
    )

    def movements(root):
        return {
            (c.get("from"), c.get("to"))
            for c in root.findall("connection")
            if c.get("from") in links
        }

    if movements(net) != movements(ET.parse(out / "base.net.xml")):
        raise ValueError("Turn inventory changed")
    rows = []
    for seed in range(101, 106):
        for rule, source in [("right_before_left", original), ("priority", out)]:
            row = queue(out / f"{rule}_{seed}", routes, source / "base.net.xml", seed, rule)
            if row["loaded"] != 914 or row["collisions"] or row["teleports"]:
                raise ValueError(row)
            rows.append(row)
            print(rule, seed, row["running"], row["loop_stopped"], flush=True)
    table(REPORT / "geometry_replay.csv", rows)


if __name__ == "__main__":
    replay()
