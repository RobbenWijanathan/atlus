"""Independent checks of network, route pairing, raw telemetry and score arithmetic."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import math
import re
import xml.etree.ElementTree as ET


from atlus.data import file_hash, write_json
from .acquire_v2 import OUT, manifest, name
from .assess_inbound import verify_stats
from .geometry import REPORT, table
from .graph_v2 import from_catalog
from .demand_v2 import requests
from .routing_v2 import assign
from .prepare_v2 import write_routes
from .warnings_v2 import full_log
from .net_v2 import audit_network
from .plan_inbound_v2 import read
from .policy_v2 import realize
from .sumo_v2 import factors, arguments, instruments
from .tiles import catalog


def require(ok, message):
    if not ok:
        raise ValueError(message)


def warnings(folder):
    """Return affected external roads, junctions and individual raw warning examples."""
    edges, nodes, examples = set(), set(), []
    for line in full_log(folder).read_text(encoding="utf8").splitlines():
        if not line.startswith("Warning:") or "total messages of type" in line:
            continue
        found = re.findall(r"\be(\d+)(?:_0)?\b", line)
        junctions = re.findall(r"junction '(\d+)'", line)
        edges.update(map(int, found))
        nodes.update(map(int, junctions))
        examples.append(dict(message=line[9:], edges=" ".join(found), nodes=" ".join(junctions)))
    return edges, nodes, examples


def inputs(folder, cell, graph):
    rows = read(folder / "requests.csv")
    n = cell["load"]
    require(len(rows) == n and {r["id"] for r in rows} == set(map(str, range(n))), "Request IDs")
    demand = {}
    for r in rows:
        require(
            0 <= int(r["scheduled"]) < 3600
            and 3000 <= float(r["distance"]) < 6000
            and r["status"] in ("pending", "no_path"),
            "Workload",
        )
        demand[r["id"]] = tuple(
            r[k] for k in ("scheduled", "edge_from", "from_m", "edge_to", "to_m", "distance")
        )
    records = {r["id"]: r for r in rows if r["status"] == "pending"}
    policy = realize(graph, cell["policy"])
    allowed = {t for t, flag in zip(graph.movements, policy.movement_mask) if flag}
    net = folder.parent / ("network-" + cell["policy"])
    require(
        file_hash(folder / "base.net.xml")
        == json.loads((net / "conversion.json").read_bytes())["sha256"],
        "Network differs from conversion",
    )
    audit_network(graph, policy, folder / "base.net.xml")
    edges, nodes, examples = warnings(net)
    speed = factors(cell["driver_seed"], n)
    planned, drivers = [
        ET.parse(folder / k).findall("vehicle") for k in ("routes.xml", "drivers.xml")
    ]
    require(len(planned) == len(drivers) == len(records), "Route count")
    routes = {}
    exposed = 0
    for v, d in zip(planned, drivers):
        k = v.get("id")
        ratio = d.attrib.pop("speedFactor")
        require(
            k in records
            and k not in routes
            and d.attrib == v.attrib
            and ratio == f"{speed[int(k)]:.6f}"
            and v.get("depart") == records[k]["scheduled"],
            "Unmatched driver or route",
        )
        path = v.find("route").get("edges")
        require(path == d.find("route").get("edges"), "Changed driver path")
        indices = [int(e[1:]) for e in path.split()]
        require(
            indices and all(pair in allowed for pair in zip(indices, indices[1:])), "Illegal turn"
        )
        distance = math.fsum(graph.arcs[i].length for i in indices[:-1])
        distance += float(v.get("arrivalPos")) - float(v.get("departPos"))
        require(abs(distance - float(records[k]["route_m"])) < 0.00002, "Route distance")
        exposed += int(any(i in edges or graph.arcs[i].v in nodes for i in indices))
        routes[k] = (v.get("departPos"), v.get("arrivalPos"), path, ratio)
    return demand, routes, exposed, examples


def independent_scores(folder, cell, demand, routes, points):
    states = {k: "no_path" for k in demand if k not in routes}
    seconds = {}
    for t in ET.parse(folder / "trips.xml").findall("tripinfo"):
        k = t.get("id")
        require(
            k in routes and k not in states and t.get("vaporized", "") in ("", "end"),
            "Trip IDs or removal",
        )
        depart, arrival = float(t.get("depart")), float(t.get("arrival"))
        scheduled = int(demand[k][0])
        if t.get("vaporized") == "end":
            require(
                arrival == -1 and (depart < 0 or depart + float(t.get("duration")) == 7200),
                "Unexpected removal before horizon",
            )
        if depart >= 0:
            require(
                scheduled <= depart < 7200
                and abs(float(t.get("speedFactor")) - float(routes[k][3])) < 0.00001,
                "Driver or departure mismatch",
            )
        if arrival >= 0:
            require(0 <= depart <= arrival <= 7200, "Invalid arrival")
            seconds[k] = arrival - scheduled
            states[k] = "arrived"
        else:
            states[k] = "unfinished" if depart >= 0 else "not_inserted"
    require(states.keys() == demand.keys(), "Missing tripinfo")
    results = read(folder / "outcomes.csv")
    require(
        len(results) == len(states) and {r["id"] for r in results} == states.keys(), "Outcome IDs"
    )
    total = []
    for r in results:
        k = r["id"]
        elapsed = seconds.get(k, math.inf)
        require(
            tuple(
                r[key]
                for key in ("scheduled", "edge_from", "from_m", "edge_to", "to_m", "distance")
            )
            == demand[k],
            "Changed trip fields",
        )
        require(
            states[k] == r["status"] and math.isclose(float(r["elapsed"]) * 60, elapsed),
            "Incorrect request outcome",
        )
        reference = float(demand[k][-1]) * 3.6 / 40
        total.append(max(0.0, min(1.0, (4 * reference - elapsed) / (3 * reference))))
    counts = Counter(states.values())
    require(
        math.isclose(points, 100 * math.fsum(total) / cell["load"], abs_tol=1e-7), "Score mismatch"
    )
    verify_stats(folder, dict(requested=cell["load"], teleports=0, collisions=0), counts)
    return counts


def summary(folder, counts):
    steps = ET.parse(folder / "summary.xml").findall("step")
    require([float(s.get("time")) for s in steps] == list(range(0, 7200, 60)), "Minute coverage")
    final = counts["unfinished"] + counts["not_inserted"]
    active = [int(s.get("running")) + int(s.get("waiting")) for s in steps] + [final]
    require(all(a >= b for a, b in zip(active[60:], active[61:])), "New demand in clearance")
    require(
        all(int(s.get(k)) == 0 for s in steps for k in ("teleports", "collisions", "discarded")),
        "Invalid summary",
    )
    flat = active[90] == final > 0
    halted = flat and all(
        int(t.get("running")) == int(t.get("halting")) > 0 and float(t.get("meanSpeed")) == 0
        for t in steps[-30:]
    )
    return dict(
        active_3600=active[60],
        active_5400=active[90],
        active_7200=final,
        flat=int(flat),
        standstill=int(halted),
        peak_waiting=max(int(t.get("waiting")) for t in steps),
    )


def telemetry(folder, counts):
    """Use native distance and time including internal junction links."""
    profile = []
    with gzip.open(folder / "links.xml.gz") as f:
        for _, block in ET.iterparse(f):
            if block.tag != "interval":
                continue
            begin = len(profile) * 300
            require(
                float(block.get("begin")) == begin and float(block.get("end")) == begin + 300,
                "Interval mismatch",
            )
            seen = set()
            seconds = metres = halted = 0.0
            arrivals = departures = 0
            for e in block:
                i = e.get("id")
                require(i not in seen, "Duplicate link measurement")
                seen.add(i)
                s, h, m = [
                    float(e.get(k, 0)) for k in ("sampledSeconds", "waitingTime", "distance")
                ]
                require(all(math.isfinite(v) and v >= 0 for v in (s, h, m)), "Invalid link data")
                seconds += s
                halted += h
                metres += m
                arrivals += int(e.get("arrived"))
                departures += int(e.get("departed"))
            profile.append(
                dict(
                    begin=begin,
                    accumulation=seconds / 300,
                    production_mps=metres / 300,
                    halting=halted / 300,
                    arrivals=arrivals,
                    departures=departures,
                )
            )
            block.clear()
    require(len(profile) == 24, "Five-minute coverage")
    require(
        sum(r["arrivals"] for r in profile) == counts["arrived"]
        and sum(r["departures"] for r in profile) == counts["arrived"] + counts["unfinished"],
        "Link counters disagree",
    )
    return profile


def read_score(folder, cell):
    result = json.loads((folder / "run.json").read_bytes())
    require(
        result["cell"] == cell
        and result["execution"]["command"][1:] == arguments(cell["driver_seed"]),
        "Run configuration",
    )
    for key in ("requests.csv", "routes.xml", "drivers.xml", "sensors.xml", "base.net.xml"):
        require(result["inputs"][key] == file_hash(folder / key), "Input hash mismatch")
    return result["points"]


def audit(folder, cell, graph, recovered=False):
    from .sumo_v2 import outcomes

    seconds = verify_raw(folder, cell)
    if recovered and (folder / "verified.json").exists():
        previous = json.loads((folder / "verified.json").read_bytes())
        for key, digest in previous["hashes"].items():
            require(file_hash(folder / key) == digest, "Changed recovery evidence " + key)
        points = previous["record"]["points"]
    else:
        points = outcomes(folder) if recovered else read_score(folder, cell)
    demand, routes, exposed, examples = inputs(folder, cell, graph)
    counts = independent_scores(folder, cell, demand, routes, points)
    profile = telemetry(folder, counts)
    trace = summary(folder, counts)
    record = dict(
        **cell,
        points=points,
        seconds=seconds,
        arrived=counts["arrived"],
        running=counts["unfinished"],
        waiting=counts["not_inserted"],
        no_path=counts["no_path"],
        backlog=trace["active_7200"] / cell["load"],
        exposed=exposed,
        warning_examples=len(examples),
        **trace,
    )
    return record, demand, routes, profile, examples


# In this initial panel the parser rejected SUMO's end-of-horizon flag.
# Only the postprocessing changed. Keep original attempts, failures and hashes.
ORIGINAL_PARSER = "a304ff3c62b235fefc6183674cb8c3c591766b029a7aaf3849d264b4408032bc"


def verify_raw(folder, cell):
    stats = folder / "stats.xml"
    with stats.open(encoding="utf8") as f:
        head = f.read(8192)
    config = ET.fromstring(
        head[
            head.index("<sumoConfiguration") : head.index("</sumoConfiguration>")
            + len("</sumoConfiguration>")
        ]
    )
    for tag, value in [
        ("seed", cell["driver_seed"]),
        ("end", 7200),
        ("time-to-teleport", -1),
        ("route-files", "drivers.xml"),
        ("net-file", "base.net.xml"),
        ("additional-files", "sensors.xml"),
        ("summary-output.period", 60),
        ("tripinfo-output.write-unfinished", "true"),
        ("tripinfo-output.write-undeparted", "true"),
        ("precision", 6),
        ("summary-output", "summary.xml"),
        ("tripinfo-output", "trips.xml"),
    ]:
        require(
            config.find(".//" + tag).get("value") == str(value), "Mismatched SUMO setting " + tag
        )
    sensor = ET.parse(folder / "sensors.xml").find("edgeData")
    require(
        sensor is not None
        and sensor.attrib
        == dict(
            id="v2",
            file="links.xml.gz",
            period="300",
            withInternal="true",
            excludeEmpty="true",
            speedThreshold="0.1",
        ),
        "Sensor settings changed",
    )
    perf = ET.parse(stats).find("performance")
    require(
        float(perf.get("begin")) == 0 and float(perf.get("end")) == 7200, "Incomplete simulation"
    )
    return float(perf.get("clockDuration"))


def validate_pairs(cases):
    # One sentinel bank and engine per map. Compare common prefixes at every load.
    ref = {}
    for cell, demand, routes in cases:
        for k, request in demand.items():
            require(ref.setdefault(("trip", k), request) == request, "Unpaired requests")
            route = routes.get(k)
            if route:
                require(ref.setdefault(("speed", k), route[-1]) == route[-1], "Unpaired driver")
            require(ref.setdefault((cell["policy"][2], k), route) == route, "Unpaired route")


def confirm_regeneration(folder, graph, cell, bank, cache):
    """Reconstruct all panel inputs independently of an attempt's success marker."""
    from .routing_v2 import Bank, RouteLedger

    policy = realize(graph, cell["policy"])
    mask = policy.movement_mask
    key = (mask, cell["load"], cell["driver_seed"])
    if key not in cache:
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            n = cell["load"]
            if mask not in cache:
                cache[mask] = assign(graph, mask, bank)
            write_routes(
                graph,
                policy,
                Bank(graph.digest, bank.trips[:n]),
                RouteLedger(graph.digest, cache[mask].routes[:n]),
                p,
            )
            instruments(p, cell["driver_seed"], n)
            cache[key] = {
                k: file_hash(p / k)
                for k in ("requests.csv", "routes.xml", "drivers.xml", "sensors.xml")
            }
    for k, expected in cache[key].items():
        require(file_hash(folder / k) == expected, "Regeneration mismatch " + k)


def validate_panel(out=OUT):
    plan = json.loads((out / "design.json").read_bytes())
    expected = manifest()
    old = plan["files"]["sumo_v2"] == ORIGINAL_PARSER
    if old:
        require(
            expected["files"]["sumo_v2"]
            == "2f5016f096e530caad6c553fdd4cbe731249d4e64f085c752295d9978a440b58",
            "Unexpected parser revision",
        )
        expected["files"]["sumo_v2"] = ORIGINAL_PARSER
    if (
        old
        and plan["files"]["graph_v2"]
        == "c694a6444e46a7d7e89f4dc61b10af2f275bb9ca290600762a7ba12c9e0a23bc"
    ):
        # Compatibility is limited to the audited import precision revision.
        # Each original graph digest and every generated input must match below.
        require(
            expected["files"]["graph_v2"]
            == "1d151796108f632aebdd63e5082c59d4adca945d79f07cea1b71d694b108955d",
            "Unexpected graph revision",
        )
        expected["files"]["graph_v2"] = plan["files"]["graph_v2"]
    require(plan == expected, "Acquisition protocol changed")
    failed = {}
    for file in out.glob("*/attempt-*/failure.json"):
        meta = json.loads(file.read_bytes())
        if old and meta["error"] == "ValueError('Removed, unexpected or duplicated trip')":
            require(name(meta["cell"]) not in failed, "Multiple recovery candidates")
            failed[name(meta["cell"])] = file.parent
    sources = {r["city_id"]: r for r in catalog()}
    ledger, series, details = [], [], {}
    for city in sorted({c["city_id"] for c in plan["cells"]}):
        graph = from_catalog(sources[city])
        require(
            json.loads((out / city / "graph_meta.json").read_bytes())
            == dict(source=sources[city]["graph_sha256"], graph=graph.digest),
            "Source mismatch",
        )
        cases, cache = [], {}
        bank = requests(
            graph, "inbound", next(c["request_seed"] for c in plan["cells"] if c["city_id"] == city)
        )
        for c in plan["cells"]:
            if c["city_id"] != city:
                continue
            key = name(c)
            folder = out / key
            recovered = not (folder / "run.json").exists()
            if recovered:
                require(key in failed, "Missing run " + key)
                folder = failed[key]
                require(
                    json.loads((folder / "failure.json").read_bytes())["cell"] == c,
                    "Attempt mismatch",
                )
            confirm_regeneration(folder, graph, c, bank, cache)
            record, demand, routes, profile, examples = audit(folder, c, graph, recovered)
            record.update(recovered=int(recovered), path=folder.relative_to(out).as_posix())
            cases.append((c, demand, routes))
            ledger.append(record)
            series.extend(dict(cell=key, **p) for p in profile)
            details[city, c["policy"]] = examples
            write_json(
                folder / "verified.json",
                dict(
                    record=record,
                    hashes={
                        k: file_hash(folder / k)
                        for k in (
                            "requests.csv",
                            "routes.xml",
                            "drivers.xml",
                            "base.net.xml",
                            "sensors.xml",
                            "stats.xml",
                            "summary.xml",
                            "trips.xml",
                            "links.xml.gz",
                            "outcomes.csv",
                        )
                    },
                ),
            )
        validate_pairs(cases)
        print(city, len(cases), flush=True)
    table(REPORT / "ann_v2_sentinel_runs.csv", ledger)
    table(REPORT / "ann_v2_sentinel_profile.csv", series)
    table(
        REPORT / "ann_v2_sentinel_warnings.csv",
        [
            dict(city=city, policy=code, **r)
            for (city, code), items in details.items()
            for r in items
        ],
    )
    return ledger


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print("Verified", len(validate_panel(args.output)), "sentinels")
