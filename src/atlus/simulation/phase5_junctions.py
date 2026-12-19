"""Low-load intervention on temporary network copies only."""

import csv
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from .r4p5_data import ROOT
from .r4_score import utility
from .r4_3d_run import run


def verify_lengths(net, wd, ledger, original):
    via = {(c.get("from"), c.get("to")): c.get("via") for c in net.findall("connection")}
    lengths = {x.get("id"): float(x.get("length")) for x in net.iter("lane")}
    errors = []
    for v in ET.parse(wd / "drivers.xml").iter("vehicle"):
        vid = v.get("id")
        if float(original[vid].get("arrival")) < 0:
            continue
        path = v.find("route").get("edges").split()
        actual = float(original[vid].get("routeLength"))
        extra = 0
        for a, b in zip(path, path[1:]):
            lane = via[a, b]
            seen = set()
            while lane:
                if lane in seen:
                    raise ValueError("Internal loop")
                seen.add(lane)
                extra += lengths[lane]
                lane = via[lane.rsplit("_", 1)[0], b]
        errors.append(abs(actual - float(ledger[int(vid)]["route_m"]) - extra))
    return len(errors), max(errors)


def intervention(job):
    i, case, mode = job
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp, zipfile.ZipFile(case["archive"]) as z:
        wd = Path(tmp)
        z.extract("drivers.xml", wd)
        net = ET.fromstring(z.read("base.net.xml"))
        original = {v.get("id"): v for v in ET.fromstring(z.read("trips.xml"))}
        ledger = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
        args = json.loads(z.read("result.json"))["arguments"]
        count, err = verify_lengths(net, wd, ledger, original)
        changed = 0
        for edge in net.findall("edge"):
            for lane in edge.findall("lane"):
                if edge.get("function") == "internal":
                    if mode == "length":
                        lane.set("length", str(max(0.01, float(lane.get("length")) * 0.5)))
                        changed += 1
                    elif float(lane.get("speed")) < 11.11111:
                        lane.set("speed", "11.11111")
                        changed += 1
                elif abs(float(lane.get("speed")) - 40 / 3.6) > 1e-4:
                    raise ValueError("Nonstandard speed")
        ET.ElementTree(net).write(wd / "base.net.xml", encoding="utf-8")
        stats = run(wd, "sumo", args, timeout=300)
        after = {v.get("id"): v for v in ET.parse(wd / "trips.xml").getroot()}
        last = ET.parse(wd / "summary.xml").findall("step")[-1]
        if set(original) != set(after) or int(last.get("teleports")) or int(last.get("collisions")):
            raise ValueError("Changed drivers or intervention")
        totals = np.zeros(5)
        for r in ledger:
            if r["id"] not in original:
                continue
            a, b = original[r["id"]], after[r["id"]]
            dist = float(r["distance"])
            walk = 0.72 * (float(r["walk_start"]) + float(r["walk_end"]))

            def score(v):
                arrival = float(v.get("arrival"))
                return utility(dist, arrival - float(r["scheduled"]) + walk) if arrival >= 0 else 0

            totals[:2] += [score(a), score(b)]
            if float(a.get("arrival")) >= 0:
                totals[2:] += [
                    float(r["route_m"]),
                    float(a.get("routeLength")),
                    utility(dist, 0.09 * float(a.get("routeLength")) + walk),
                ]
        if not np.isclose(totals[0] / len(ledger), case["service"]):
            raise ValueError("Original drift")
        return dict(
            count=count,
            max_error=err,
            profile=i,
            seed=case["seed"],
            gain=(totals[1] - totals[0]) / len(ledger),
            excess=totals[3] / totals[2] - 1,
            changed=changed,
            warnings=stats["warnings"],
            length_loss=case["proxy"] - case["failure"] - totals[4] / len(ledger),
        )


if __name__ == "__main__":
    data = json.loads((ROOT / "mechanisms.json").read_bytes())
    panel = json.loads((ROOT / "panel/index.json").read_bytes())["rows"]
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "speed"
    if mode not in ("speed", "length"):
        raise ValueError("Unknown mode")
    jobs = [
        (i, c, mode)
        for i, (low, high) in data.items()
        if panel[int(i)]["width"] == 2.5
        for c in low
    ]
    with ProcessPoolExecutor(3) as pool:
        out = list(pool.map(intervention, jobs))
    (ROOT / f"junction_{mode}.json").write_text(json.dumps(out, indent=2))
    print(len(out), "replays")
