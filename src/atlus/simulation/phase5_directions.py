"""Blind audit of direction flags. Only network and converter material from reserves."""

from collections import Counter
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from .r4p5_data import ROOT


def inspect(net, log):
    xml = ET.fromstring(net)
    junctions = {
        x.get("id"): (float(x.get("x")), float(x.get("y"))) for x in xml.findall("junction")
    }
    edges = {e.get("id"): e for e in xml.findall("edge") if e.get("from")}
    flagged = set(re.findall("turnarounds computation at junction '([^']+)'", log.decode()))

    def shape(e):
        if e.get("shape"):
            return [tuple(map(float, p.split(","))) for p in e.get("shape").split()]
        return [junctions[e.get(k)] for k in ("from", "to")]

    bad = []
    for c in xml.findall("connection"):
        if c.get("from").startswith(":"):
            continue
        a, b = [edges[c.get(k)] for k in ("from", "to")]
        if a.get("to") != b.get("from"):
            raise ValueError("Discontinuous")
        endpoint = a.get("from") == b.get("to")
        marked = c.get("dir") in ("t", "T")
        if marked or endpoint:
            same = shape(a) == shape(b)[::-1]
            if same != endpoint or endpoint != marked:
                bad.append(
                    dict(
                        pair=[c.get("from"), c.get("to")],
                        junction=a.get("to"),
                        flagged=a.get("to") in flagged,
                        endpoint=endpoint,
                        reverse=same,
                        direction=c.get("dir"),
                        state=c.get("state"),
                        marked=marked,
                    )
                )
    return dict(ambiguous=len(flagged), discrepancies=bad)


def main():
    windows = []
    for r in json.loads((ROOT / "admission.json").read_bytes())["windows"]:
        windows.append(("development", r["city"], str(r["km"]), r.get("error", "candidate")))
    for role, x in json.loads((ROOT / "coverage.json").read_bytes()).items():
        for city, widths in x["cities"].items():
            windows.extend((role, city, w, v) for w, v in widths.items())
    out = []
    for role, city, w, status in windows:
        folder = (
            (ROOT.parent / "r4d" if role == "development" else ROOT / "sealed" / role) / city / w
        )
        info = dict(role=role, city=city, width=w, status=status)
        if status == "generation quarantine":
            info["reason"] = json.loads((folder / "error.json").read_bytes())["reason"]
        if (folder / "record.json").exists():
            with zipfile.ZipFile(sorted(folder.glob("*.zip"))[0]) as z:
                info.update(inspect(z.read("base.net.xml"), z.read("netconvert.log")))
        out.append(info)
    if len(out) != 128:
        raise ValueError("Missing windows")
    (ROOT / "directions_audit.json").write_text(json.dumps(out, indent=2))
    print(
        Counter(
            (v["role"], v["status"] == "candidate", bool(v["discrepancies"]))
            for v in out
            if "discrepancies" in v
        )
    )


if __name__ == "__main__":
    main()
