"""Layer A pilot conversion and per-trip routing checks. No input from field observations."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh

from .geometry import BANDS, ROOT, REPORT, catalog, graph, score, table, propose, evaluate
from .experiment import run
from .assess_geometry import read


def convert(net, folder):
    nodes, edges = ET.Element("nodes"), ET.Element("edges")
    for i, (x, y) in enumerate(net.nodes):
        ET.SubElement(nodes, "node", id=str(i), x=str(x), y=str(y), type="right_before_left")
    lookup, adjacent = {}, [[] for _ in net.nodes]
    for k, ((wkb, u, v), flags) in enumerate(sorted(net.arcs.items())):
        line = sh.from_wkb(wkb)
        for rev in (0, 1):
            if not flags[rev]:
                continue
            a, b = (v, u) if rev else (u, v)
            eid = f"e{k}_{rev}"
            length = line.length
            points = list(line.coords)[:: (-1 if rev else 1)]
            shape = " ".join(f"{x:.4f},{y:.4f}" for x, y in points)
            ET.SubElement(
                edges,
                "edge",
                {
                    "id": eid,
                    "from": str(a),
                    "to": str(b),
                    "shape": shape,
                    "length": str(length),
                    "speed": str(40 / 3.6),
                    "numLanes": "1",
                    "allow": "passenger",
                    "priority": "1",
                },
            )
            lookup[wkb, u, v, rev] = eid
            adjacent[a].append((b, length, eid))
    ET.ElementTree(nodes).write(folder / "nodes.xml")
    ET.ElementTree(edges).write(folder / "edges.xml")
    # Layer A has no turn bans. State every connected directed pair explicitly,
    # including reversals, instead of relying on geometric turn inference.
    connections = ET.Element("connections")
    wanted = set()
    for incoming in adjacent:
        for j, _, a in incoming:
            for _, _, b in adjacent[j]:
                ET.SubElement(
                    connections, "connection", {"from": a, "to": b, "fromLane": "0", "toLane": "0"}
                )
                wanted.add((a, b))
    ET.ElementTree(connections).write(folder / "connections.xml")
    run(
        folder,
        "netconvert",
        [
            "-n",
            "nodes.xml",
            "-e",
            "edges.xml",
            "-o",
            "base.net.xml",
            "--precision",
            "5",
            "-x",
            "connections.xml",
            "--xml-validation",
            "never",
        ],
        timeout=600,
    )
    # Use the compiled movement inventory to catch illegal turns before SUMO.
    compiled, turns = {}, set()
    for _, e in ET.iterparse(folder / "base.net.xml"):
        if e.tag == "edge" and e.get("from"):
            compiled[e.get("id")] = (int(e.get("from")), int(e.get("to")))
        if e.tag == "connection":
            turns.add((e.get("from"), e.get("to")))
        e.clear()
    expected = {eid: (i, j) for i, arcs in enumerate(adjacent) for j, _, eid in arcs}
    if expected != compiled:
        raise ValueError("Layer A changed graph connectivity")
    if not wanted.issubset(turns):
        raise ValueError(f"Missing {len(wanted - turns)} explicitly specified turns")
    access = {
        (i, rev): lookup[line.wkb, int(u), int(v), rev]
        for i, (line, (u, v)) in enumerate(zip(net.lines, net.ends))
        for rev in (0, 1)
        if net.allowed[i, rev]
    }
    return adjacent, access, turns


def route(net, adj, access, edges, offsets, target):
    """Reconstruct the exact directed static route, without entering forbidden directions."""
    a, b = edges
    x, y = offsets
    for rev in (0, 1):
        depart = net.length[a] - x if rev else x
        arrival = net.length[b] - y if rev else y
        if a == b and net.allowed[a, rev] and abs(arrival - depart - target) < 1e-5:
            return [access[a, rev]], depart, arrival
    for rev in (0, 1):
        head = x if rev else net.length[a] - x
        start = net.ends[a, 1 - rev]
        if head > 1e-7 and not net.allowed[a, rev]:
            continue
        for last in (0, 1):
            tail = net.length[b] - y if last else y
            end = net.ends[b, last]
            if tail > 1e-7 and not net.allowed[b, last]:
                continue
            if abs(head + net.dist[start, end] + tail - target) > 1e-5:
                continue
            ids = [access[a, rev]] if head > 1e-7 else []
            depart = net.length[a] - head if ids else 0
            current = start
            while current != end:
                current, _, eid = next(
                    (j, length, eid)
                    for j, length, eid in adj[current]
                    if abs(length + net.dist[j, end] - net.dist[current, end]) < 1e-6
                    and net.dist[j, end] < net.dist[current, end]
                )
                ids.append(eid)
            if tail > 1e-7:
                ids.append(access[b, last])
            return ids, depart, tail if tail > 1e-7 else "max"
    raise ValueError("No route consistent with static distance")


def sample(d, eligible, work, volume, seed):
    """Nested randomized permutations within 500 m bins. Balance remainders across seeds."""
    lo, hi = BANDS[work]
    rng = np.random.default_rng([seed, list(BANDS).index(work), 1])
    bins = [
        rng.permutation(np.flatnonzero(eligible & (d >= x) & (d < x + 500)))
        for x in range(lo, hi, 500)
    ]
    order = rng.permutation(len(bins))
    quota, remainder = divmod(volume, len(bins))
    if any(len(bins[j]) < quota + (i < remainder) for i, j in enumerate(order)):
        raise ValueError("Need extended request bank")
    return [bins[order[i % len(bins)]][i // len(bins)] for i in range(volume)]


FIELDS = ("edge", "offset", "path", "direct", "eligible")


def bank(net, city, work, seed, volume):
    # Extend in shared deterministic blocks, independently of reachability.
    if seed == 101:
        with np.load(ROOT / "geometry" / (city + ".npz")) as ledger:
            if not np.array_equal(ledger["ends"], net.ends):
                raise ValueError("Network order mismatch")
            arrays = [ledger[work + "_" + k] for k in FIELDS]
    else:
        _, data = evaluate(net, work, propose(work, 10000, seed))
        arrays = [data[k] for k in FIELDS]
    while True:
        try:
            sample(arrays[3], arrays[4], work, volume, seed)
            return arrays
        except ValueError:
            n = len(arrays[3])
            if n >= 50 * volume:
                raise
            count = min(10000, 50 * volume - n)
            _, data = evaluate(net, work, propose(work, count, seed + 100000 * (n // 10000)))
            arrays = [np.concatenate([arr, data[k]]) for k, arr in zip(FIELDS, arrays)]


def simulate(
    folder,
    city,
    net,
    adj,
    access,
    turns,
    work,
    volume,
    seed,
    arrays,
    *,
    simulation_seed=None,
    trace=False,
):
    edges, offsets, path, d, eligible = arrays
    chosen = sample(d, eligible, work, volume, seed)
    schedule = np.random.default_rng([seed, list(BANDS).index(work), 2]).integers(
        0, 3600, size=volume
    )
    xml = ET.Element("routes")
    log = []
    for i, depart in sorted(zip(chosen, schedule), key=lambda p: p[1]):
        key = str(i)
        item = dict(
            id=key,
            scheduled=int(depart),
            distance=d[i],
            edge_from=edges[i, 0],
            edge_to=edges[i, 1],
            from_m=offsets[i, 0],
            to_m=offsets[i, 1],
            status="no_path",
            elapsed=np.inf,
        )
        log.append(item)
        if not np.isfinite(path[i]):
            continue
        ids, x, y = route(net, adj, access, edges[i], offsets[i], path[i])
        if any(pair not in turns for pair in zip(ids, ids[1:])):
            item["status"] = "missing_turn"
            continue
        v = ET.SubElement(
            xml,
            "vehicle",
            id=key,
            depart=str(depart),
            departPos=str(round(float(x), 5)),
            arrivalPos=y if isinstance(y, str) else str(round(float(y), 5)),
        )
        ET.SubElement(v, "route", edges=" ".join(ids))
        item["status"] = "pending"
    ET.ElementTree(xml).write(folder / "routes.xml")
    table(folder / "requests.csv", log)
    result = dict(
        city_id=city,
        work=work,
        seed=seed,
        requested=volume,
        no_path=sum(x["status"] == "no_path" for x in log),
        missing_turn=sum(x["status"] == "missing_turn" for x in log),
        arrived=None,
        collisions=None,
        teleports=None,
        points=None,
        status="conversion_review",
        seconds=None,
    )
    if result["missing_turn"]:
        return result
    engine_seed = seed if simulation_seed is None else simulation_seed
    extra = ["--summary-output", "summary.xml", "--summary-output.period", "60"] if trace else []
    execution = run(
        folder,
        "sumo",
        [
            "-n",
            "../base.net.xml",
            "-r",
            "routes.xml",
            "--seed",
            str(engine_seed),
            *extra,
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
        ],
        timeout=1800,
    )
    result["seconds"] = execution["seconds"]
    stats = ET.parse(folder / "stats.xml")
    result["teleports"] = int(stats.find("teleports").get("total"))
    result["collisions"] = int(stats.find("safety").get("collisions"))
    by_id = {x["id"]: x for x in log if x["status"] == "pending"}
    if len(by_id) != int(stats.find("vehicles").get("loaded")):
        raise ValueError("Unexpected loaded vehicle count")
    for t in ET.parse(folder / "trips.xml").findall("tripinfo"):
        item = by_id.pop(t.get("id"))
        arrival = float(t.get("arrival"))
        if arrival >= 0 and not t.get("vaporized"):
            item.update(status="arrived", elapsed=(arrival - item["scheduled"]) / 60)
        else:
            item["status"] = "unfinished" if float(t.get("depart")) >= 0 else "not_inserted"
    for item in by_id.values():
        item["status"] = "not_inserted"
    result["arrived"] = sum(x["status"] == "arrived" for x in log)
    if result["collisions"] or result["teleports"]:
        result["status"] = "incident"
    else:
        result["status"] = "complete"
        result["points"] = score([x["distance"] * 0.0015 for x in log], [x["elapsed"] for x in log])
    table(folder / "requests.csv", log)
    return result


def execute(job):
    row, out, seeds, loads, works = job
    city = row["city_id"]
    folder = out / city
    folder.mkdir()
    _, net = graph(row)
    conversion = convert(net, folder)
    records = []
    for seed in seeds:
        for work in works:
            try:
                arrays = bank(net, city, work, seed, max(loads))
            except ValueError as exc:
                if str(exc) != "Need extended request bank":
                    raise
                records.extend(
                    dict(
                        city_id=city,
                        work=work,
                        seed=seed,
                        requested=n,
                        no_path=None,
                        missing_turn=None,
                        arrived=None,
                        collisions=None,
                        teleports=None,
                        points=None,
                        status="unsupported",
                        seconds=None,
                        error=str(exc),
                        proposals=50 * max(loads),
                    )
                    for n in loads
                )
                table(folder / "coverage.csv", records)
                continue
            for volume in loads:
                cell = folder / f"{work}_{volume}_{seed}"
                cell.mkdir()
                try:
                    record = simulate(cell, city, net, *conversion, work, volume, seed, arrays)
                    record["error"] = ""
                except Exception as exc:
                    record = dict(
                        city_id=city,
                        work=work,
                        seed=seed,
                        requested=volume,
                        no_path=None,
                        missing_turn=None,
                        arrived=None,
                        collisions=None,
                        teleports=None,
                        points=None,
                        status="error",
                        seconds=None,
                        error=str(exc),
                    )
                record["proposals"] = len(arrays[3])
                records.append(record)
                table(folder / "coverage.csv", records)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "layer_a_range")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", nargs="+", type=int, default=[101])
    p.add_argument(
        "--loads", nargs="+", type=int, choices=[250, 1000, 4000, 16000], default=[250, 1000]
    )
    p.add_argument("--workloads", nargs="+", choices=list(BANDS), default=list(BANDS))
    args = p.parse_args()
    if len(set(args.workloads)) != len(args.workloads):
        p.error("Duplicate workload")
    if len(set(args.loads)) != len(args.loads) or len(set(args.seeds)) != len(args.seeds):
        p.error("Duplicate cell specification")
    pilot = {r["city_id"] for r in read(REPORT / "geometry_cohort.csv") if r["pilot"] == "True"}
    jobs = [
        (r, args.output, args.seeds, args.loads, args.workloads)
        for r in catalog()
        if r["city_id"] in pilot
    ]
    if len(jobs) != 24:
        raise ValueError("Missing pilot cities")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for group in pool.map(execute, jobs) for r in group]
    table(args.output / "coverage.csv", rows)
    print("Complete", sum(r["status"] == "complete" for r in rows), "of", len(rows))
    if any(r["status"] == "error" for r in rows):
        raise SystemExit(1)
