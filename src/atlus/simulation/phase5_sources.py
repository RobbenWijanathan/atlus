"""Check archived geometry against source identities without reading outcomes."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import tempfile
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from .r4p5_banks import ROOT, inventory, d
from .net_v2 import audit_network, convert


def worker(job):
    row, windows = job
    links = list(d.roads(row))
    out = []
    for rec in windows:
        city, w = rec["city"], rec["width"]
        km = float(w)
        g, _ = d.connected(links, km)
        s = next(d.scenarios(g))
        info = dict(city=city, role=rec["role"], width=w, arcs=len(g.arcs))
        out.append(info)
        reason = rec.get("reason", "")
        if reason == "Outside support":
            scale = np.array([111320 * np.cos(np.deg2rad(row["center"][1])), 111320])
            info.update(
                size=len(g.arcs) > 7592,
                bounds=bool(
                    np.min(abs((np.array(row["bounds"]).reshape(2, 2) - row["center"]) * scale))
                    < km * 500
                ),
            )
            continue
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            target = Path(folder) / "base.net.xml"
            if reason.startswith("Compiled edge mismatch"):
                try:
                    convert(g, s.policy, folder)
                except ValueError as err:
                    if str(err) != reason:
                        raise
                    eid = reason.split()[-1]
                    a = g.arcs[int(eid[1:])]
                    edge = ET.parse(target).find(f"./edge[@id='{eid}']")
                    info.update(
                        expected_length=a.length,
                        actual_length=float(edge.find("lane").get("length")),
                        expected=[a.u, a.v],
                        actual=[edge.get("from"), edge.get("to")],
                    )
                else:
                    raise ValueError("Mismatch not reproduced")
                continue
            base = (
                ROOT.parent / "r4d"
                if rec["role"] == "development"
                else ROOT / "sealed" / rec["role"]
            )
            with zipfile.ZipFile(sorted((base / city / w).glob("*.zip"))[0]) as z:
                z.extract("base.net.xml", folder)
            audit_network(g, s.policy, target)
            info.update(verified=True, returns=0, reverse=0, other=0)
            for x in rec["discrepancies"]:
                if not x["flagged"]:
                    continue
                a, b = [g.arcs[int(e[1:])] for e in x["pair"]]
                if a.u == b.v:
                    info["returns"] += 1
                    info["reverse"] += int(a.road == b.road)
                else:
                    info["other"] += 1
    print(row["city"], flush=True)
    return out


if __name__ == "__main__":
    windows = json.loads((ROOT / "directions_audit.json").read_bytes())
    jobs = []
    for row in inventory():
        items = [
            w
            for w in windows
            if w["city"] == row["city"]
            and (
                w["status"] == "Turnaround direction conflict"
                or w.get("reason", "").startswith(("Outside", "Compiled"))
            )
        ]
        if items:
            jobs.append((row, items))
    with ProcessPoolExecutor(3) as pool:
        results = [v for batch in pool.map(worker, jobs) for v in batch]
    (ROOT / "source_checks.json").write_text(json.dumps(results, indent=2))
