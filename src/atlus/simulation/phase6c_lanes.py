"""Post-hoc development analysis of compiled lane lengths. Never used as model features."""

import json
import zipfile
from xml.etree import ElementTree as ET
import numpy as np
from .phase6c_stalls import A, DEST, read, sha


def run():
    chains = {x["bank"]: x for x in read(DEST / "chains.json")}
    scores = read(A / "verified.json")
    result = []
    for row in read(A / "panel/index.json")["rows"]:
        if not row["real"]:
            continue
        first, second = row["bank_ids"][1]
        path = A / "banks" / (first + ".zip")
        if sha(path) != scores[first]["sha"]:
            raise ValueError("Corrupt bank")
        with zipfile.ZipFile(path) as z:
            net = ET.fromstring(z.read("base.net.xml"))
        lanes = {e.get("id"): float(e.get("length")) for e in net.iter("lane")}
        with np.load(A / "panel/maps" / (row["key"] + ".npz")) as z:
            graph = z["arc"][:, 0]
        ext = {f"e{i}_0": float(x) for i, x in enumerate(graph)}
        sizes = np.array([lanes[k] for k in ext])
        district = dict(
            city=row["group"],
            width=row["width"],
            arcs=len(graph),
            stalls=sum(h in chains for h in (first, second)),
            cycles=[],
        )
        for d in (0.21, 1, 5):
            district[str(d)] = [int(sum(graph < d)), int(sum(sizes < d))]
        for h in (first, second):
            if h not in chains:
                continue
            with zipfile.ZipFile(A / "banks" / (h + ".zip")) as z:
                other = ET.fromstring(z.read("base.net.xml"))
                if lanes != {e.get("id"): float(e.get("length")) for e in other.iter("lane")}:
                    raise ValueError("Lane mismatch")
            vehicles = {
                v.get("id"): v.get("lane") for v in ET.parse(DEST / (h + ".xml")).getroot()[-1]
            }
            for c in chains[h]["25"]["stable"]:
                ids = sorted(set(vehicles[v] for v in c["ids"]))
                district["cycles"].append(
                    dict(
                        bank=h,
                        vehicles=c["size"],
                        max_gap=c["largest_gap"],
                        lanes={i: [ext.get(i), lanes[i]] for i in ids},
                    )
                )
        result.append(district)
    (DEST / "lane_lengths.json").write_text(json.dumps(result, indent=2))
    for d in (0.21, 1, 5):
        for stall in (False, True):
            rows = [r for r in result if bool(r["stalls"]) == stall]
            print(d, stall, len(rows), sum(r[str(d)][1] > 0 for r in rows))
    for r in result:
        if r["city"].startswith("durban"):
            print(r["width"], r["0.21"], [x["lanes"] for x in r["cycles"]])


if __name__ == "__main__":
    run()
