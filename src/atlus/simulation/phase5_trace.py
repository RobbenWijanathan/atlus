"""Replay one registered bank per flagged city with traffic telemetry for attribution.
A stationary queue is an observational diagnostic, not proof of the initiating cause.
"""

from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile
from .r4p5_banks import d, ROOT
from .r4_3d_run import run


def inspect(city):
    folder = d.ROOT / city / "2.5"
    rec = json.loads((folder / "record.json").read_bytes())
    case = next(x for x in rec["cases"] if x["load"] == 2000 and x["seed"] == 4200101)
    file = folder / case["file"]
    if d.sha(file) != case["sha"]:
        raise ValueError("Archive drift")
    with TemporaryDirectory(dir=ROOT) as tmp, zipfile.ZipFile(file) as z:
        wd = Path(tmp)
        result = json.loads(z.read("result.json"))
        for name in ["base.net.xml", "drivers.xml"]:
            z.extract(name, wd)
        # Keep the same driver RNG. Verify per-vehicle movement times after attaching telemetry.
        args = result["arguments"] + ["--fcd-output", "positions.xml", "--device.fcd.period", "15"]
        run(wd, "sumo", args, timeout=900)

        def trips(net):
            return {
                e.get("id"): (e.get("depart"), e.get("arrival"), e.get("arrivalLane"))
                for e in net.iter("tripinfo")
            }

        if trips(ET.parse(wd / "trips.xml")) != trips(ET.fromstring(z.read("trips.xml"))):
            raise ValueError("Telemetry changed trajectories")
        net = ET.parse(wd / "base.net.xml")
        lanes = {
            l.get("id"): (e.get("to"), float(l.get("length")))
            for e in net.iter("edge")
            for l in e.iter("lane")
        }
        routes = {
            v.get("id"): v.find("route").get("edges").split()
            for v in ET.parse(wd / "drivers.xml").iter("vehicle")
        }
        since = {}
        first = None
        steps = []
        for _, elem in ET.iterparse(wd / "positions.xml"):
            if elem.tag != "timestep":
                continue
            now = int(float(elem.get("time")))
            stuck = defaultdict(list)
            for v in elem:
                if float(v.get("speed")) < 0.1:
                    stuck[v.get("lane")].append((float(v.get("pos")), v.get("id")))
            for l in list(since):
                if len(stuck.get(l, ())) < 3:
                    del since[l]
            for l, vehicles in stuck.items():
                if len(vehicles) < 3 or l.startswith(":"):
                    continue
                since.setdefault(l, now)
                if first is None and now - since[l] >= 120:
                    pos, vid = max(vehicles)
                    path = routes[vid]
                    j = path.index(l[:-2])
                    downstream = path[j + 1] + "_0" if j + 1 < len(path) else None
                    first = dict(
                        start=since[l],
                        confirmed=now,
                        lane=l,
                        junction=lanes[l][0],
                        length=lanes[l][1],
                        stationary=len(vehicles),
                        head_distance=round(lanes[l][1] - pos, 2),
                        downstream=downstream,
                        downstream_stopped=len(stuck.get(downstream, ())),
                        downstream_metres=lanes[downstream][1] if downstream else None,
                    )
            steps.append(
                dict(time=now, vehicles=len(elem), stationary=sum(map(len, stuck.values())))
            )
            elem.clear()
        summary = ET.parse(wd / "summary.xml").findall("step")[-1]
        out = dict(
            city=city,
            seed=4200101,
            load=2000,
            replay=True,
            first=first,
            end=steps[-1],
            horizon=result["horizon"],
            counts=result["counts"],
            halting=int(summary.get("halting")),
            teleports=int(summary.get("teleports")),
        )
        d.freeze(ROOT / (city + "-trace.json"), out)
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    for city in ("baku__azerbaijan", "chennai__india", "hyderabad__india"):
        inspect(city)
