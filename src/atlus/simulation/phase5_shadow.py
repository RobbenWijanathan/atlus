"""Outcome-blind sensitivity only. Never writes the admission or coverage files."""

from collections import Counter
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from .r4p5_data import ROOT


def review(xml, log, check):
    if not check.get("verified") or check["reverse"] or check["other"]:
        return False
    flagged = set(re.findall("turnarounds computation at junction '([^']+)'", log.decode()))
    lanes = {v.get("id") for v in xml.iter("lane")}
    edges = {
        v.get("id"): (v.get("from"), v.get("to")) for v in xml.findall("edge") if v.get("from")
    }
    seen = set()
    returns = 0
    for c in xml.findall("connection"):
        if c.get("from").startswith(":"):
            continue
        u, v = edges[c.get("from")]
        j, w = edges[c.get("to")]
        if j != v or c.get("via") not in lanes or c.get("state") not in ("m", "M", "="):
            return False
        if v in flagged:
            seen.add(v)
            if (u == w) != (c.get("dir") in ("t", "T")):
                if u != w or c.get("dir") not in ("l", "r"):
                    return False
                returns += 1
    return seen == flagged and returns > 0 and returns == check["returns"]


def main():
    def load(name):
        return json.loads((ROOT / (name + ".json")).read_bytes())

    sources = {(x["city"], x["width"]): x for x in load("source_checks")}
    rows = load("directions_audit")
    out = {}
    for role in ("development", "calibration", "confirmation"):
        pairs = []
        for x in rows:
            if x["role"] != role:
                continue
            city, w = x["city"], x["width"]
            if x["status"] == "Turnaround direction conflict":
                # Earlier blind pass already checked geometry flags and lane lengths/speeds.
                folder = ROOT.parent / "r4d" if role == "development" else ROOT / "sealed" / role
                with zipfile.ZipFile(sorted((folder / city / w).glob("*.zip"))[0]) as z:
                    if not review(
                        ET.fromstring(z.read("base.net.xml")),
                        z.read("netconvert.log"),
                        sources[city, w],
                    ):
                        continue
            elif x["status"] != "candidate":
                continue
            pairs.append([city, w])
        cities = {c for c, w in pairs}
        out[role] = dict(windows=pairs, cities=len(cities))
        if role == "development":
            roles = {x["city"]: x["roles"] for x in load("admission")["windows"]}
            out[role]["folds"] = [Counter(roles[c][i] for c in cities) for i in range(3)]
        print(role, len(cities), len(pairs))
    (ROOT / "eligibility_sensitivity.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
