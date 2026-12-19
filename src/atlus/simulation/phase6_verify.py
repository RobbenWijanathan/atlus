"""Independent audit from archived requests and corrected trip timing."""

import csv
import io
import json
import math
from xml.etree import ElementTree as ET
from pathlib import Path
import zipfile
from .phase6_campaign import OUT, sha


def validate(job, event):
    key = job["digest"]
    path = OUT / "banks" / (key + ".zip")
    source = Path(job["path"])
    if event["key"] != key or sha(path) != event["sha"] or sha(source) != key:
        raise ValueError("Bank digest mismatch")
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(source) as old:
        if z.testzip() is not None:
            raise ValueError("Corrupt result")
        score = json.loads(z.read("score.json"))
        orig = json.loads(old.read("result.json"))
        if (
            score["digest"] != key
            or score["cut"] != orig["horizon"]
            or score["end"] != score["cut"] + (1800 if job["load"] >= 2000 else 0)
        ):
            raise ValueError("Wrong cutoff")
        rows = list(csv.DictReader(io.StringIO(old.read("ledger.csv").decode())))
        stats = ET.fromstring(z.read("stats.xml"))
        if (
            int(stats.find("teleports").get("total"))
            or int(stats.find("safety").get("collisions"))
            or float(stats.find("performance").get("end")) != score["end"]
        ):
            raise ValueError("Runtime failure")
        original = {
            v.get("id"): v for v in ET.fromstring(old.read("drivers.xml")).findall("vehicle")
        }
        for v in ET.fromstring(z.read("drivers.xml")).findall("vehicle"):
            u = original[v.get("id")]
            if any(u.get(a) != v.get(a) for a in ("depart", "speedFactor")) or u.find("route").get(
                "edges"
            ) != v.find("route").get("edges"):
                raise ValueError("Altered routes")
        trips = {t.get("id"): t for t in ET.fromstring(z.read("trips.xml")).findall("tripinfo")}
        if trips.keys() != original.keys() or len(rows) != job["load"]:
            raise ValueError("Driver mismatch")
        values = []
        late = 0
        for k, t in trips.items():
            r = rows[int(k)]
            if r["id"] != k:
                raise ValueError("ID mismatch")
            arrival = float(t.get("arrival"))
            if arrival >= score["cut"]:
                late += 1
            if 0 <= arrival < score["cut"]:
                elapsed = (
                    arrival
                    - float(r["scheduled"])
                    + 0.72 * (float(r["walk_start"]) + float(r["walk_end"]))
                )
                values.append(
                    min(
                        100.0, max(0.0, 100.0 * (4.0 - elapsed / (0.09 * float(r["distance"]))) / 3)
                    )
                )
        if (
            late != score["extra"]
            or len(values) != score["counts"].get("arrived", 0)
            or sum(score["counts"].values()) != len(rows)
            or abs(score["completion"] - 100 * len(values) / len(rows)) > 1e-9
            or abs(score["points"] - math.fsum(values) / len(rows)) > 1e-8
        ):
            raise ValueError("Recomputed target mismatch")
    return dict(score, sha=event["sha"], seed=job["seed"], load=job["load"])
