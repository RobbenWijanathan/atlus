"""Verify packaged data and quantify network geometry sensitivity on the paired cohort."""

import json
import hashlib
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from .phase6_campaign import ROOT, OUT, read, freeze, sha


def main():
    release = read(OUT / "release.json")
    with zipfile.ZipFile(OUT / "development.zip") as z:
        data = z.read("panel/index.json")
        if hashlib.sha256(data).hexdigest() != release["signature"]:
            raise ValueError("Panel signature")
        panel = json.loads(data)
        for k, digest in panel["files"].items():
            if hashlib.sha256(z.read(f"panel/maps/{k}.npz")).hexdigest() != digest:
                raise ValueError("Map drift")
        for k in ("verified", "audit"):
            name = k + ".json"
            if hashlib.sha256(z.read(name)).hexdigest() != sha(OUT / name):
                raise ValueError("Artifact drift")
    prior = read(ROOT / "panel/index.json")["rows"]
    latest = {r["key"]: r for r in panel["rows"]}
    result = {}

    def stats(z):
        xml = ET.fromstring(z.read("base.net.xml"))
        arcs = [x for x in xml.findall("edge") if x.get("from")]
        return {a.get("id"): float(a.find("lane").get("length")) for a in arcs}

    def trips(z):
        return {
            v.get("id") for v in ET.fromstring(z.read("trips.xml")) if float(v.get("arrival")) >= 0
        }

    for key, (low, _) in read(ROOT / "mechanisms.json").items():
        old = prior[int(key)]
        if old["group"] in panel["excluded"]:
            continue
        row = latest[old["key"]]
        total = 0
        for v, digest in zip(sorted(low, key=lambda x: x["seed"]), row["bank_ids"][0], strict=True):
            if sha(Path(v["archive"])) != digest:
                raise ValueError("Not the same route bank")
            with (
                zipfile.ZipFile(v["archive"]) as before,
                zipfile.ZipFile(OUT / "banks" / (digest + ".zip")) as after,
            ):
                ids = trips(before)
                if trips(after) != ids:
                    raise ValueError("Different completion population")
                if not total:
                    a, b = stats(before), stats(after)
                    if a.keys() != b.keys():
                        raise ValueError("External inventory")
                total += len(ids)
        result[key] = dict(
            group=row["group"],
            real=row["real"],
            width=row["width"],
            severe=row["severe"],
            trips=total,
            arcs=len(a),
            old_m=sum(a.values()),
            new_m=sum(b.values()),
            old_sub5=sum(x < 5 for x in a.values()),
            new_sub5=sum(x < 5 for x in b.values()),
        )
    freeze(OUT / "geometry_check.json", result)
    for severe in (False, True):
        sub = [
            x for x in result.values() if x["real"] and x["width"] == 2.5 and x["severe"] == severe
        ]
        print(
            "severe",
            severe,
            len(sub),
            np.mean(
                [
                    [x["new_m"] / x["old_m"], x["old_sub5"] / x["arcs"], x["new_sub5"] / x["arcs"]]
                    for x in sub
                ],
                0,
            ),
        )
    print(len(result), sum(x["trips"] for x in result.values()))


if __name__ == "__main__":
    main()
