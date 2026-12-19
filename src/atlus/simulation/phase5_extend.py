"""Diagnostic horizon extension. No training labels or reserved archives changed."""

import json
from pathlib import Path
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
import xml.etree.ElementTree as ET
import networkx as nx
from .r4p5_data import ROOT, sha
from .r4_3d_run import run


def queue_cycles(frame, routes):
    # Directed dependency between stopped lane heads and occupied next lanes.
    heads = {}
    for v in frame:
        lane = v.get("lane")
        if lane.startswith(":"):
            continue
        if lane not in heads or float(v.get("pos")) > float(heads[lane].get("pos")):
            heads[lane] = v
    dependencies = nx.DiGraph()
    for lane, v in heads.items():
        route = routes[v.get("id")]
        edge = lane.rsplit("_", 1)[0]
        if route.count(edge) != 1:
            continue
        i = route.index(edge)
        if float(v.get("speed")) < 0.1 and i + 1 < len(route):
            dependencies.add_edge(lane, route[i + 1] + "_0")
    return [sorted(c) for c in nx.strongly_connected_components(dependencies) if len(c) > 1]


def extend(job):
    key, path, digest = job
    if sha(path) != digest:
        raise ValueError("Archive drift")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp, zipfile.ZipFile(path) as z:
        wd = Path(tmp)
        for file in ("base.net.xml", "drivers.xml"):
            z.extract(file, wd)
        args = json.loads(z.read("result.json"))["arguments"]
        i = args.index("--end") + 1
        end = int(args[i])
        args[i] = str(end + 1800)
        args += ["--fcd-output", "frames.xml", "--device.fcd.period", "600"]
        run(wd, "sumo", args, timeout=900)
        before = ET.fromstring(z.read("trips.xml"))
        after = ET.parse(wd / "trips.xml").getroot()

        def prefix(xml, attr):
            return {v.get("id"): v.get(attr) for v in xml if 0 <= float(v.get(attr)) < end}

        for attr in ("depart", "arrival"):
            if prefix(before, attr) != prefix(after, attr):
                raise ValueError("Prefix drift")
        routes = {
            v.get("id"): v.find("route").get("edges").split()
            for v in ET.parse(wd / "drivers.xml").iter("vehicle")
        }
        frames = [v for v in ET.parse(wd / "frames.xml").getroot() if float(v.get("time")) >= end]
        loops = [queue_cycles(v, routes) for v in frames]
        persistent = [x for x in loops[0] if all(x in s for s in loops)] if len(loops) >= 2 else []
        last = ET.parse(wd / "summary.xml").findall("step")[-1]
        n = sum(float(v.get("arrival")) >= 0 for v in before)
        final = sum(float(v.get("arrival")) >= 0 for v in after)
        if int(last.get("teleports")) or int(last.get("collisions")):
            raise ValueError("Runtime intervention")
        result = dict(
            profile=key,
            source=str(path),
            arrived=n,
            extra=final - n,
            cycles=persistent,
            active=int(last.get("running")),
            waiting=int(last.get("waiting")),
            halting=int(last.get("halting")),
            frames=len(loops),
        )
        print(key, final - n, result["active"], len(persistent), flush=True)
        return result


def main():
    data = json.loads((ROOT / "mechanisms.json").read_bytes())
    jobs = []
    for k, (low, high) in data.items():
        if sum(v["completion"] for v in low) - sum(v["completion"] for v in high) >= 10 * len(low):
            for x in high:
                p = Path(x["archive"])
                jobs.append((k, p, sha(p)))
    if len(jobs) != 24:
        raise ValueError("Unexpected synthetic severe subset")
    for city in ("baku__azerbaijan", "chennai__india", "hyderabad__india"):
        folder = ROOT.parent / "r4d" / city / "2.5"
        for x in json.loads((folder / "record.json").read_bytes())["cases"]:
            if x["load"] == 2000:
                jobs.append((city, folder / x["file"], x["sha"]))
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(extend, jobs))
    (ROOT / "extended.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
