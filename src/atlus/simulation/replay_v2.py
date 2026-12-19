"""Diagnostic replays outside the v2 panel. Compare exact trip outcomes before interpreting traces."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import shutil
import xml.etree.ElementTree as ET

from atlus.data import file_hash
from .acquire_v2 import OUT, name, panel
from .experiment import run
from .sumo_v2 import arguments
from .audit_v2 import warnings
from .geometry import REPORT, table


def locate(cell, root=OUT):
    normal = root / name(cell)
    if normal.exists():
        return normal
    matches = [
        f.parent
        for f in (root / cell["city_id"]).glob("attempt-*/failure.json")
        if json.loads(f.read_bytes())["cell"] == cell
    ]
    if len(matches) != 1:
        raise ValueError("Expected one matching simulation")
    return matches[0]


def trips(folder):
    return {
        t.get("id"): (t.get("depart"), t.get("arrival"), t.get("speedFactor"), t.get("waitingTime"))
        for t in ET.parse(folder / "trips.xml").findall("tripinfo")
    }


def replay(cell):
    source = locate(cell)
    folder = OUT / "diagnostics" / name(cell)
    if not (folder / "trips.xml").exists():
        folder.mkdir(parents=True, exist_ok=True)
        for k in ("base.net.xml", "drivers.xml", "sensors.xml"):
            shutil.copyfile(source / k, folder / k)
        run(
            folder,
            "sumo",
            arguments(cell["driver_seed"])
            + [
                "--fcd-output",
                "positions.xml.gz",
                "--device.fcd.period",
                "10",
                "--fcd-output.attributes",
                "id,lane,pos,speed",
            ],
            timeout=1800,
        )
    for key in ("base.net.xml", "drivers.xml", "sensors.xml"):
        if file_hash(folder / key) != file_hash(source / key):
            raise ValueError("Changed replay input " + key)
    if trips(source) != trips(folder):
        raise ValueError("Different trip outcomes in " + name(cell))
    roads, nodes, _ = warnings(source.parent / ("network-" + cell["policy"]))
    ends = {
        e.get("id"): int(e.get("to"))
        for e in ET.parse(folder / "base.net.xml").findall("edge")
        if e.get("to") is not None
    }
    streaks = {}
    rows = []
    expected = 0
    with gzip.open(folder / "positions.xml.gz") as f:
        for _, step in ET.iterparse(f):
            if step.tag != "timestep":
                continue
            time = int(float(step.get("time")))
            if float(step.get("time")) != expected:
                raise ValueError("Replay coverage")
            expected += 10
            stopped = {}
            for v in step:
                if float(v.get("speed")) < 0.1:
                    key = v.get("id"), v.get("lane"), v.get("pos")
                    stopped[key] = streaks.get(key, time)
            streaks = stopped
            for (k, lane, pos), start in stopped.items():
                if time - start == 300:
                    edge = lane.rsplit("_", 1)[0]
                    node = ends.get(edge)
                    marked = (
                        int(int(edge[1:]) in roads or node in nodes) if node is not None else ""
                    )
                    rows.append(
                        dict(
                            city=cell["city_id"],
                            policy=cell["policy"],
                            start=start,
                            trip=k,
                            lane=lane,
                            pos=pos,
                            node=node,
                            warning=marked,
                        )
                    )
            step.clear()
    if expected != 7200:
        raise ValueError("Incomplete replay")
    print(name(cell), len(rows), "persistent sampled stops", flush=True)
    return rows


if __name__ == "__main__":
    pairs = {"auckland": ("LFA", "PFA"), "campinas": ("PFA", "SFA")}
    cells = [c for c in panel() if c["policy"] in pairs.get(c["city_id"].split("__")[0], ())]
    if len(cells) != 4:
        raise ValueError("Expected four replays")
    with ProcessPoolExecutor(3) as pool:
        records = [r for batch in pool.map(replay, cells) for r in batch]
    table(REPORT / "ann_v2_sentinel_stops.csv", records)
