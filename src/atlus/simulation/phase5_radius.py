"""Development-only sensitivity of triangular layouts to a 10 m junction radius."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import zipfile
import xml.etree.ElementTree as ET
from .r4p5_data import ROOT, sha
from . import r4_3f_radius as original


def replay(job):
    key, side, banks = job
    source = Path(banks[0][0]["archive"]).parent
    meta = json.loads((source / "verified.json").read_bytes())
    r = meta["row"]
    if r["family"] != "triangular" or r["split"] != "train":
        raise ValueError("Unsupported experiment")
    a, b = original.pair(r)
    s = next(original.scenarios(a))
    if side:
        s = original.edit_scenario(s, b)
    results = []
    with TemporaryDirectory(dir=ROOT) as folder:
        wd = Path(folder)
        # Only this isolated process uses the alternate conversion radius.
        old = original.RADIUS
        try:
            original.RADIUS = 10
            warnings = original.network(s, wd)
        finally:
            original.RADIUS = old
        if warnings:
            raise ValueError("Conversion warnings")
        for cases in banks:
            for case in cases:
                path = Path(case["archive"])
                if path.parent != source or sha(path) != meta["files"][path.name]:
                    raise ValueError("Source changed")
                with zipfile.ZipFile(path) as z:
                    spec = json.loads(z.read("result.json"))
                    if spec["graph"] != s.graph.digest:
                        raise ValueError("Wrong map")
                    z.extract("drivers.xml", wd)
                if sha(wd / "drivers.xml") != spec["drivers_sha"]:
                    raise ValueError("Drivers changed")
                stats = original.run(wd, "sumo", spec["arguments"], timeout=600)
                end = ET.parse(wd / "summary.xml").findall("step")[-1]
                if stats["warnings"] or int(end.get("collisions")) or int(end.get("teleports")):
                    raise ValueError("Runtime issue")
                arrived = sum(
                    float(x.get("arrival")) >= 0 for x in ET.parse(wd / "trips.xml").getroot()
                )
                results.append(
                    dict(
                        profile=key,
                        group=r["group"],
                        seed=case["seed"],
                        load=case["load"],
                        baseline=case["completion"],
                        alternative=100 * arrived / case["load"],
                        halted=int(end.get("halting")),
                    )
                )
    print(key, len(results), flush=True)
    return results


if __name__ == "__main__":
    data = json.loads((ROOT / "mechanisms.json").read_bytes())
    rows = json.loads((ROOT / "panel/index.json").read_bytes())["rows"]
    jobs = [
        (k, rows[int(k)]["side"], banks)
        for k, banks in data.items()
        if rows[int(k)]["family"] == "triangular"
    ]
    if len(jobs) != 18:
        raise ValueError("Unexpected sample")
    with ProcessPoolExecutor(4) as pool:
        out = [x for batch in pool.map(replay, jobs) for x in batch]
    (ROOT / "radius_replay.json").write_text(json.dumps(out, indent=2))
