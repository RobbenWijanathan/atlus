"""Matched S60 sensitivity analysis. Never modify a campaign cell or add training labels."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from .ann_v2_bundle import PROTOCOL, sha, dump
from .audit_v2 import verify_raw, summary, telemetry
from .campaign_v2 import BASE, ROOT, name, locate, validate_files, RAW, network, execute
from .demand_v2 import requests
from .experiment import binary
from .graph_v2 import from_catalog
from .net_v2 import audit_network, install_programs
from .plan_inbound_v2 import REPORT
from .policy_v2 import realize
from .snapshot_v2 import reconstruct, require
from .sumo_v2 import simulate
from .tiles import catalog

OUT = ROOT / "signal_cycle_01"
REFERENCE = ROOT / "cycle_reference_01"


def frozen():
    require(sha(BASE / "design.json") == PROTOCOL, "different campaign")
    cfg = json.loads((BASE / "design.json").read_bytes())
    for k, digest in cfg["binaries"].items():
        require(sha(binary(k)) == digest, "changed executable " + k)
    for k, digest in cfg["files"].items():
        require(sha(Path(__file__).with_name(k + ".py")) == digest, "changed source " + k)
    jobs = [
        c
        for c in cfg["cells"]
        if c["panel"] and (c["policy"], c["load"], c["bank"], c["engine"]) == ("SFA", 4000, 1, 1)
    ]
    require(len(jobs) == len({c["group"] for c in jobs}) == 24, "replication set")
    return jobs


def reference_path(c):
    local = REFERENCE / name(c)
    return local if (local / "verified.json").is_file() else BASE / name(c)


def ensure_reference(c, g):
    if (reference_path(c) / "verified.json").is_file():
        return
    city = REFERENCE / c["city_id"]
    city.mkdir(parents=True, exist_ok=True)
    policy = realize(g, c["policy"])
    net = network(city, g, policy)
    bank = requests(g, "inbound", c["request_seed"])
    # Recheck after conversion in case the main worker just published it.
    if not (BASE / name(c) / "verified.json").is_file():
        execute(REFERENCE, c, g, policy, net, bank, {}, {}, set(), PROTOCOL)


def source(c):
    folder = reference_path(c)
    item = json.loads((folder / "verified.json").read_bytes())
    require(item["protocol"] == PROTOCOL and item["cell"] == c, "wrong reference")
    raw = locate(c) if item["inherited"] else folder
    validate_files(raw, item["hashes"])
    return raw, item


def cycle_stats(path):
    approaches = Counter()
    shares = []
    for _, prog in ET.iterparse(path):
        if prog.tag == "tlLogic":
            times = [int(t.get("duration")) for t in prog.findall("phase")]
            n = len(times) // 3
            approaches[n] += 1
            shares.extend(t / sum(times) for t in times[::3])
        if prog.tag != "phase":
            prog.clear()
    return dict(
        controllers=sum(approaches.values()),
        arms=dict(sorted(approaches.items())),
        mean_green=sum(shares) / len(shares) if shares else None,
    )


def stripped(path):
    root = ET.parse(path).getroot()
    for logic in root.iter("tlLogic"):
        for phase in logic.findall("phase"):
            logic.remove(phase)
    return ET.tostring(root)


def run_pair(args):
    c, row, fill = args
    city = c["city_id"]
    final = OUT / city
    g = from_catalog(row)
    if fill:
        ensure_reference(c, g)
        ensure_reference(dict(c, policy="PFA"), g)
    if final.exists():
        return "cached " + city
    ref, item = source(c)
    audit_network(g, realize(g, "SFA"), ref / "base.net.xml")
    baseline = reconstruct(ref, 4000)
    require(
        abs(baseline["points"] - item["record"]["points"]) < 1e-7
        and baseline["backlog"] == item["record"]["backlog"],
        "reference outcome",
    )
    with TemporaryDirectory(dir=OUT) as work:
        folder = Path(work) / city
        folder.mkdir()
        for f in ("base.net.xml", "routes.xml", "requests.csv"):
            shutil.copyfile(ref / f, folder / f)
        net = folder / "base.net.xml"
        a = cycle_stats(net)
        install_programs(net, 60)
        audit_network(g, realize(g, "S60"), net)
        require(stripped(net) == stripped(ref / "base.net.xml"), "non-phase changes")
        b = cycle_stats(net)
        require(a["arms"] == b["arms"], "different approaches")
        if a["controllers"]:
            trial = dict(c, policy="S60", diagnostic="cycle_01")
            simulate(folder, trial)
            for f in ("requests.csv", "routes.xml", "drivers.xml", "sensors.xml"):
                require(sha(folder / f) == item["hashes"][f], "unmatched " + f)
            verify_raw(folder, trial)
            new = reconstruct(folder, 4000)
            result = json.loads((folder / "run.json").read_bytes())
            require(abs(result["points"] - new["points"]) < 1e-7, "trial outcome")
            counts = Counter(
                arrived=new["arrived"], unfinished=new["running"], not_inserted=new["waiting"]
            )
            trace = summary(folder, counts)
            telemetry(folder, counts)
            hashes = {k: sha(folder / k) for k in RAW}
        else:
            new, trace, hashes = baseline, item["record"], {}
        record = dict(
            city=city,
            group=c["group"],
            controllers=a["controllers"],
            green90=a["mean_green"],
            green60=b["mean_green"],
            service90=baseline["points"],
            service60=new["points"],
            change=new["points"] - baseline["points"],
            backlog90=baseline["backlog"],
            backlog60=new["backlog"],
            stopped90=item["record"]["standstill"],
            stopped60=trace["standstill"],
        )
        dump(
            folder / "pair.json",
            dict(
                protocol=PROTOCOL,
                cell=c,
                reference=item["hashes"],
                hashes=hashes,
                arms=a["arms"],
                record=record,
            ),
        )
        folder.rename(final)
    return city + " " + str(round(record["change"], 3))


def safe_pair(args):
    try:
        return run_pair(args)
    except Exception as e:
        return "FAILED " + args[0]["city_id"] + " " + repr(e)


def report(jobs):
    records = []
    for c in jobs:
        k = c["city_id"]
        folder = OUT / k
        if (folder / "pair.json").exists():
            pair = json.loads((folder / "pair.json").read_bytes())
            path = reference_path(c)
            current = json.loads((path / "verified.json").read_bytes())
            validate_files(locate(c) if current["inherited"] else path, current["hashes"])
            origins = {
                code: (
                    "isolated"
                    if reference_path(dict(c, policy=code)).is_relative_to(REFERENCE)
                    else "campaign"
                )
                for code in ("PFA", "SFA")
            }
            require(
                pair["protocol"] == PROTOCOL
                and pair["cell"] == c
                and pair["reference"] == current["hashes"],
                "stale pair",
            )
            if pair["record"]["controllers"]:
                validate_files(folder, pair["hashes"])
            records.append(
                dict(
                    status="paired" if pair["record"]["controllers"] else "no-op",
                    source90=origins["SFA"],
                    sourceP=origins["PFA"],
                    **pair["record"],
                )
            )
        else:
            status = (
                "unresolved"
                if (BASE / name(c) / "verified.json").exists()
                else "awaiting_reference"
            )
            records.append(dict(status=status, city=k, group=c["group"]))
    keys = list(dict.fromkeys(k for r in records for k in r))
    with (REPORT / "ann_v2_cycle.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    print(Counter(r["status"] for r in records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=0, choices=range(4))
    parser.add_argument("--fill-references", action="store_true")
    args = parser.parse_args()
    jobs = frozen()
    OUT.mkdir(exist_ok=True)
    ready = [
        c
        for c in jobs
        if (BASE / name(c) / "verified.json").exists() and not (OUT / c["city_id"]).exists()
    ]
    if args.fill_references:
        ready = [
            c
            for c in jobs
            if not (OUT / c["city_id"] / "pair.json").is_file()
            or not (reference_path(dict(c, policy="PFA")) / "verified.json").is_file()
        ]
    print("available", len(ready), flush=True)
    failures = []
    if args.workers and ready:
        rows = {r["city_id"]: r for r in catalog()}
        with ProcessPoolExecutor(args.workers) as pool:
            for result in pool.map(
                safe_pair, [(c, rows[c["city_id"]], args.fill_references) for c in ready]
            ):
                print(result, flush=True)
                if result.startswith("FAILED"):
                    failures.append(result)
    report(jobs)
    require(not failures, str(failures))
