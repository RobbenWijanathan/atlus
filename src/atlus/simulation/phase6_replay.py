"""Corrected SUMO replay. Reuse fixed development routes, never historical scores."""

import csv
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from xml.etree import ElementTree as ET
import zipfile

from .experiment import run
from .r4_score import collect, summarize
from .r4p5_data import sha

OUT = Path("dataset/outputs/r4p6a")
MIN_LENGTH = 0.10


def lengths(net):
    """Measure the compiled external lane, excluding the junction interior."""
    old, new, internal, via = {}, {}, {}, {}
    floors = 0
    for e in net.findall("edge"):
        if e.get("from") is None:
            for l in e.findall("lane"):
                internal[l.get("id")] = float(l.get("length"))
            continue
        (lane,) = e.findall("lane")
        k = e.get("id")
        old[k] = float(lane.get("length"))
        xy = [tuple(map(float, p.split(","))) for p in lane.get("shape").split()]
        size = math.fsum(math.dist(a, b) for a, b in zip(xy, xy[1:]))
        if not (math.isfinite(size + old[k]) and old[k] >= MIN_LENGTH and size > 0):
            raise ValueError("Unusable lane " + k)
        floors += int(size < MIN_LENGTH)
        new[k] = round(max(size, MIN_LENGTH), 8)
        lane.set("length", str(new[k]))
        e.attrib.pop("length", None)
    for c in net.findall("connection"):
        pair = (c.get("from"), c.get("to"))
        if pair in via:
            raise ValueError("Ambiguous lane path")
        via[pair] = c.get("via")
    turns = {}
    for (a, b), lane in via.items():
        if a not in old:
            continue
        if b not in old or not lane:
            raise ValueError("Missing internal path")
        seen = set()
        while lane:
            if lane in seen or not 0 < internal[lane] < math.inf:
                raise ValueError("Invalid internal path")
            seen.add(lane)
            lane = via[lane.rsplit("_", 1)[0], b]
        turns[a, b] = math.fsum(internal[k] for k in seen)
    return old, new, turns, floors


def remap(drivers, rows, old, new, turns):
    expected = {}
    for i, r in enumerate(rows):
        if int(r["id"]) != i:
            raise ValueError("Ledger order")
        r.update(
            id=i,
            scheduled=int(r["scheduled"]),
            distance=float(r["distance"]),
            depart=-1,
            arrival=-1,
        )
        for k in ("walk_start", "walk_end"):
            if r[k] != "":
                r[k] = float(r[k])
        if r["status"] in ("arrived", "unfinished", "not_inserted"):
            r["status"] = "pending"
        elif r["status"] not in ("coincident", "unsnappable", "no_path"):
            raise ValueError("Unknown state")
    for v in drivers.findall("vehicle"):
        k = v.get("id")
        r = rows[int(k)]
        if (
            r["status"] != "pending"
            or k in expected
            or int(v.get("depart")) != r["scheduled"]
            or float(v.get("speedFactor")) != float(r["speed_factor"])
        ):
            raise ValueError("Driver drift")
        edges = v.find("route").get("edges").split()
        endpoints = []
        for attr, e in [("departPos", edges[0]), ("arrivalPos", edges[-1])]:
            pos = float(v.get(attr))
            if not 0 <= pos <= old[e] + 1e-5:
                raise ValueError("Bad anchor")
            p = min(1.0, pos / old[e]) * new[e]
            v.set(attr, f"{p:.9f}")
            endpoints.append(p)
        external = math.fsum(new[e] for e in edges[:-1]) + endpoints[1] - endpoints[0]
        connector = math.fsum(turns[pair] for pair in zip(edges, edges[1:]))
        expected[k] = external + connector
        if expected[k] <= 0:
            raise ValueError("Degenerate trip")
    if set(expected) != {str(r["id"]) for r in rows if r["status"] == "pending"}:
        raise ValueError("Missing driver")
    return expected


def classify(active, waiting, halted, extra):
    if not active:
        if waiting:
            return "uninserted_only"
        return "cleared_late" if extra else "clear"
    if not extra and active == halted:
        return "standstill"
    return "partial" if extra else "unresolved"


def measure(wd, rows, expected, cut, end):
    collect(rows, wd, end)
    last = ET.parse(wd / "summary.xml").findall("step")[-1]
    active, waiting, halted = (int(last.get(k)) for k in ("running", "waiting", "halting"))
    observed = []
    for t in ET.parse(wd / "trips.xml").getroot():
        if float(t.get("arrival")) >= 0:
            observed.append((float(t.get("routeLength")), expected[t.get("id")]))
    if active + waiting + len(observed) != len(expected):
        raise ValueError("End counts")
    error = max((abs(x - y) for x, y in observed), default=0.0)
    if not error < 0.002:
        raise ValueError(f"Route length error {error}")
    extra = 0
    for r in rows:
        if r["arrival"] >= cut:
            extra += 1
            r["arrival"] = -1
            r["status"] = "unfinished"
        if r["depart"] >= cut:
            r.update(depart=-1, status="not_inserted")
    scores = summarize(rows)
    return dict(
        points=scores["points"],
        counts=scores["counts"],
        extra=extra,
        completion=100 * scores["counts"].get("arrived", 0) / len(rows),
        active=active,
        waiting=waiting,
        halted=halted,
        error=error,
        state=classify(active, waiting, halted, extra) if end > cut else "unextended",
        measured=math.fsum(x for x, _ in observed),
        graph_m=math.fsum(float(r["route_m"]) for r in rows if r["status"] == "arrived"),
    )


def simulate(job, wd):
    path = Path(job["path"])
    if sha(path) != job["digest"]:
        raise ValueError("Source mismatch")
    with zipfile.ZipFile(path) as z:
        spec = json.loads(z.read("result.json"))
        net = ET.fromstring(z.read("base.net.xml"))
        drivers = ET.fromstring(z.read("drivers.xml"))
        rows = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
    if (
        spec["seed"] != job["seed"]
        or spec["offered"] != len(rows)
        or len(rows) != job["load"]
        or spec["graph"] != job["graph"]
    ):
        raise ValueError("Population mismatch")
    old, new, turns, floors = lengths(net)
    expected = remap(drivers, rows, old, new, turns)
    for x, name in ((net, "base.net.xml"), (drivers, "drivers.xml")):
        ET.ElementTree(x).write(wd / name, encoding="utf-8")
    cut = int(spec["horizon"])
    end = cut + (1800 if job["load"] >= 2000 else 0)
    args = spec["arguments"]
    if (
        args[args.index("--time-to-teleport") + 1] != "-1"
        or int(args[args.index("--seed") + 1]) != int(spec["driver"])
        or int(args[args.index("--end") + 1]) != cut
    ):
        raise ValueError("Runtime drift")
    args[args.index("--end") + 1] = str(end)
    stats = run(wd, "sumo", args, timeout=1800)
    if stats["warnings"]:
        raise ValueError("SUMO warnings " + (wd / "sumo.log").read_text()[:350])
    result = measure(wd, rows, expected, cut, end)
    result.update(
        cut=cut,
        end=end,
        floors=floors,
        seconds=stats["seconds"],
        digest=job["digest"],
        old_m=sum(old.values()),
        new_m=sum(new.values()),
        args=args,
    )
    return result


def worker(job):
    key = job["digest"]
    target = OUT / "banks" / (key + ".zip")
    if target.exists():
        with zipfile.ZipFile(target) as z:
            info = json.loads(z.read("score.json"))
            if info["digest"] != key or z.testzip() is not None:
                raise ValueError("Invalid cache")
        return key, sha(target), info
    with TemporaryDirectory(dir=OUT) as folder:
        wd = Path(folder)
        info = simulate(job, wd)
        tmp = wd / "result.zip"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            z.writestr("score.json", json.dumps(info, allow_nan=False))
            for name in (
                "trips.xml",
                "summary.xml",
                "stats.xml",
                "drivers.xml",
                "base.net.xml",
                "sumo.log",
            ):
                z.write(wd / name, name)
        tmp.replace(target)
    return key, sha(target), info
