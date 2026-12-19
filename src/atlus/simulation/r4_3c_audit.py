"""Audit each effective configuration once. Index aliases separately."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import hashlib
import io
import json
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from .r4_3c import (
    ROOT,
    BASE,
    REPORT,
    identity,
    case,
    design,
    read,
    settings,
    version,
    base_version,
    load,
    horizon,
    Domain,
    sample,
    digest,
    sha,
    dump,
    table,
)
from .r4_verify import replay
from .r4_p3_data import check_raw, master, measures
from .net_v2 import audit_network

OUT = ROOT / "audit"


@lru_cache(None)
def verifier():
    return {
        k: sha(Path(__file__).with_name(k + ".py"))
        for k in ("r4_3c_audit", "r4_p3_data", "r4_verify")
    }


def base(row):
    return BASE if row["purpose"] == "3b" else ROOT


def route_check(drivers, g, p):
    allowed = {(a, b) for (a, b), flag in zip(g.movements, p.movement_mask) if flag}
    turns = 0
    for v in ET.fromstring(drivers).findall("vehicle"):
        route = [int(edge[1:]) for edge in v.find("route").get("edges").split()]
        if not route or any(j < 0 or j >= len(g.arcs) for j in route):
            raise ValueError("Bad vehicle edge")
        for pair in zip(route, route[1:]):
            if pair not in allowed:
                raise ValueError("Illegal vehicle movement")
            a, b = pair
            turns += g.arcs[a].road == g.arcs[b].road
    return turns


def verify(row, old):
    key = row["key"]
    root = base(row)
    path = root / (key + ".zip")
    archive = sha(path)
    if root == BASE and old[key] != archive:
        raise ValueError("Legacy archive drift")
    sources = verifier()
    expected_source = base_version() if root == BASE else version()
    resolve = case
    if row["purpose"] == "guard":
        from .r4_3c_corrected import version as guarded_version, guarded

        expected_source = guarded_version()
        resolve = guarded
        sources = {**sources, "guard": digest(expected_source)}
    out = OUT / (key + ".json")
    if out.exists():
        prior = json.loads(out.read_bytes())
        if (
            prior["source"] == sources
            and prior["label"]["archive"] == archive
            and prior["label"]["key"] == key
        ):
            return prior["label"]
    g, p, _ = resolve(row["name"], row["rule"])
    result = load(path, identity(row))
    if result["warnings"] or row["controls"] != digest(settings(p)) or row["graph"] != g.digest:
        raise ValueError("Runtime warning or configuration drift")
    attrs = {k: str(v) for k, v in row.items()}
    paired, _, _ = replay(root, dict(attrs, points=result["points"]))
    n, km, w, s = (row[k] for k in ("offered", "km", "workload", "seed"))
    ref = master(km, s, w, 4000)
    expected = np.column_stack((ref.xy.reshape(-1, 4) / km, ref.scheduled, ref.speeds, ref.strata))
    np.testing.assert_allclose(paired, expected[:n], atol=1e-8, rtol=0)
    if (
        result["horizon"] != horizon(sample(Domain.square(km), w, s, n))
        or result["driver"] != ref.driver
    ):
        raise ValueError("Timing or driver seed")
    with zipfile.ZipFile(path) as z, TemporaryDirectory() as tmp:
        payload = json.loads(z.read("inputs.json"))
        if (
            payload["request"] != identity(row)
            or digest(payload["settings"]) != row["controls"]
            or payload["source"] != expected_source
        ):
            raise ValueError("Source drift")
        net = Path(tmp) / "net.xml"
        net.write_bytes(z.read("base.net.xml"))
        drivers = z.read("drivers.xml")
        if (
            sha(net) != result["network_sha"]
            or hashlib.sha256(drivers).hexdigest() != result["drivers_sha"]
        ):
            raise ValueError("Network or route drift")
        audit_network(g, p, net)
        turns = route_check(drivers, g, p)
        records = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
        if Counter(r["status"] for r in records) != result["counts"]:
            raise ValueError("Status mismatch")
        check_raw(z, records, result["horizon"])
        warnings = [
            line
            for line in z.read("netconvert.log").decode().splitlines()
            if line.startswith("Warning:")
        ]
        if any("turning radius" not in line for line in warnings):
            raise ValueError(warnings[:2])
    x = measures(records)
    routed = n - x["unsnappable"] - x["coincident"] - x["no_path"]
    label = dict(
        key=key,
        archive=archive,
        **x,
        drivers=result["drivers_sha"],
        mask=digest(p.movement_mask),
        routed_pp=100 * routed / n,
        completion_pp=100 * x["arrived"] / n,
        reversals=turns,
        conversion_warnings=len(warnings),
    )
    dump(out, dict(source=sources, label=label))
    return label


def main(watch=False):
    rows = design()
    if read(REPORT / "r4_3c_plan.csv") != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("Changed design")
    old = {r["key"]: r["archive_sha"] for r in read(REPORT / "r4_3b_labels.csv")}
    unique = {r["key"]: r for r in rows}
    OUT.mkdir(exist_ok=True)
    last = time.monotonic()
    labels = {}
    while len(labels) < len(unique):
        for key, r in unique.items():
            if key in labels or not (base(r) / (key + ".zip")).exists():
                continue
            labels[key] = verify(r, old)
            last = time.monotonic()
            if len(labels) % 100 == 0:
                print(len(labels), "checked", flush=True)
        if len(labels) < len(unique):
            if not watch or time.monotonic() - last > 300:
                raise ValueError("Missing archives")
            time.sleep(20)
    same = {}
    for r in rows:
        x = labels[r["key"]]
        k = (r["graph"], r["workload"], r["seed"], r["offered"], x["mask"])
        if same.setdefault(k, x["drivers"]) != x["drivers"]:
            raise ValueError("Changed vehicle route under identical turn mask")
    table(REPORT / "r4_3c_labels.csv", [labels[k] for k in unique])


if __name__ == "__main__":
    import sys

    main("--watch" in sys.argv)
