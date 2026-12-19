"""Outcome-independent window review. Repeat the underlying R4 network and ledger checks."""

import csv
import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .r4p5_banks import inventory, ROOT, d
from .r4d_report import categories, network_digest


def movements(net, log):
    flags = categories(log)
    if flags & {"junction_shape", "other"}:
        raise ValueError("Unresolved geometry " + str(sorted(flags)))
    root = ET.fromstring(net)
    lanes = {x.get("id"): x for x in root.iter("lane")}
    internal = [x for k, x in lanes.items() if k.startswith(":")]
    for lane in lanes.values():
        length, speed = map(float, (lane.get("length"), lane.get("speed")))
        if not (np.isfinite(length + speed) and length > 0 and speed > 0):
            raise ValueError("Internal dynamics")
    if any(float(x.get("length")) < 0.01 for x in internal):
        raise ValueError("Internal connector below 1 cm")
    edges = {
        e.get("id"): (e.get("from"), e.get("to")) for e in root.findall("edge") if e.get("from")
    }
    ambiguous = set(re.findall("turnarounds computation at junction '([^']+)'", log.decode()))
    seen = set()
    count = 0
    for link in root.findall("connection"):
        a, b = link.get("from"), link.get("to")
        if a.startswith(":"):
            continue
        count += 1
        u, v = edges[a]
        j, w = edges[b]
        if v != j or link.get("state") not in ("m", "M", "=") or link.get("via") not in lanes:
            raise ValueError("Unresolved junction priority or connector")
        if v in ambiguous:
            seen.add(v)
            if (u == w) != (link.get("dir") in ("t", "T")):
                raise ValueError("Turnaround direction conflict")
    if seen != ambiguous:
        raise ValueError("Untraceable turnaround")
    return dict(flags=sorted(flags), movements=count, internal=len(internal))


def audit_window(row, links, folder, km, seeds):
    record = json.loads((folder / "record.json").read_bytes())
    g, info = d.connected(links, km)
    if record["graph"] != g.digest or len(g.arcs) > 7592:
        raise ValueError("Graph drift")
    s = next(d.scenarios(g))
    if s.rule != "PFA":
        raise ValueError("Wrong policy")
    cases = record["cases"]
    if sorted((x["load"], x["seed"]) for x in cases) != sorted(
        (n, k) for n in d.LOADS for k in seeds
    ):
        raise ValueError("Missing or duplicated banks")
    nets = set()
    flags = set()
    for case in cases:
        n, k = case["load"], case["seed"]
        spec = d.specification(dict(km=km), s, "inbound", n, k)
        file = folder / (spec["key"] + ".zip")
        if d.sha(file) != case["sha"] or case["file"] != file.name:
            raise ValueError("Archive digest")
        offers = d.sample(d.Domain.square(km), "inbound", k, n)
        with TemporaryDirectory(dir=ROOT) as temp:
            d.audit(file, spec, s, offers, Path(temp))
        with zipfile.ZipFile(file) as z:
            net = z.read("base.net.xml")
            nets.add(network_digest(net))
            log = z.read("netconvert.log")
            flags.update(categories(log))
            result = json.loads(z.read("result.json"))
            args = result["arguments"]
            if (
                args[args.index("--time-to-teleport") + 1] != "-1"
                or sum(result["counts"].values()) != n
            ):
                raise ValueError("Runtime or denominator")
            if not np.allclose(
                [case["points"], case["completion"]],
                [result["points"], 100 * result["counts"].get("arrived", 0) / n],
                atol=1e-8,
                rtol=0,
            ):
                raise ValueError("Label drift")
    if len(nets) != 1:
        raise ValueError("Network changed")
    evidence = movements(net, log)
    if set(evidence["flags"]) != flags:
        raise ValueError("Conversion flag drift")
    return dict(
        **evidence, graph=g.digest, record=d.sha(folder / "record.json"), network=nets.pop()
    )


def worker(row):
    city = row["city"]
    links = list(d.roads(row))
    for km in d.WIDTHS:
        folder = d.ROOT / city / str(km)
        path = ROOT / "qc" / f"{city}-{km}.json"
        if path.exists():
            continue
        result = dict(city=city, km=km, roles=[row[f"fold_{i}"] for i in (1, 2, 3)])
        if (folder / "record.json").exists():
            try:
                result.update(audit_window(row, links, folder, km, d.SEEDS))
                result["accepted"] = True
            except (ValueError, AssertionError) as e:
                result.update(accepted=False, error=str(e)[:200])
        else:
            reason = json.loads((folder / "error.json").read_bytes())["error"]
            result.update(accepted=False, error=reason)
        d.freeze(path, result)
        print(city, km, result.get("error", "eligible"), flush=True)


def main():
    (ROOT / "qc").mkdir(parents=True, exist_ok=True)
    rows = [x for x in inventory() if x["role"] == "development"]
    d.freeze(
        ROOT / "audit-version.json", dict(code=d.sha(Path(__file__)), source=d.digest(d.source()))
    )
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(worker, rows))
    allrows = [json.loads(p.read_bytes()) for p in sorted((ROOT / "qc").glob("*.json"))]
    if len(allrows) != 70:
        raise ValueError("Incomplete review")
    counts = [
        {
            k: len({x["city"] for x in allrows if x["accepted"] and x["roles"][i] == k})
            for k in ["fit", "stop", "assess"]
        }
        for i in range(3)
    ]
    mixed = all(c["fit"] >= 12 and c["stop"] >= 2 and c["assess"] >= 6 for c in counts)
    print(counts, mixed, flush=True)
    d.freeze(ROOT / "admission.json", dict(mixed=mixed, counts=counts, windows=allrows))


if __name__ == "__main__":
    main()
