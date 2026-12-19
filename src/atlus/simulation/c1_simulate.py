"""One audited C1 trial. Observed service never enters model inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time
import zipfile
from xml.etree import ElementTree as ET
import numpy as np
from .c1_graphs import ROOT, paths, read_graph, save, d
from .r4_simulation import prepare, sample, horizon, arguments, run, table, protocol, load
from .phase6_replay import lengths, remap, measure

RUNS = ROOT / "labels"
# Include low and high, both repeats, before filling the curve.
ORDER = ((0, 0), (4, 0), (0, 1), (4, 1), (2, 0), (2, 1), (1, 0), (1, 1), (3, 0), (3, 1))


def trial(r, i):
    level, rep = ORDER[i]
    return dict(
        id=r["id"],
        step=i,
        level=level,
        repeat=rep,
        seed=r["seeds"][rep],
        offered=r["loads"][level],
        pattern=r["pattern"],
        policy=r["policy"],
    )


def signature():
    return dict(
        protocol(),
        **{
            k: d.sha(Path(__file__).with_name(k + ".py"))
            for k in (
                "phase6_audit",
                "r4d_report",
                "phase6_replay",
                "c1_sources",
                "c1_plan",
                "c1_graphs",
                "c1_simulate",
            )
        },
        plan=d.sha(ROOT / "plan.json"),
    )


def audit_conversion(g, wd, policy):
    """Recover individual IDs if netconvert summarized repeated warnings."""
    from .phase6_audit import audit_turns
    from .r4d_report import network_digest

    source = wd / "base.net.xml"
    log = (wd / "netconvert.log").read_bytes()
    expanded = b" total messages " in log or b"junction '%'" in log
    if expanded:
        if policy != "PFA":
            raise ValueError("Unexpected control")
        run(
            wd,
            "netconvert",
            [
                "-n",
                "nodes.xml",
                "-e",
                "edges.xml",
                "-x",
                "connections.xml",
                "-o",
                "detail.net.xml",
                "--precision",
                "5",
                "--xml-validation",
                "never",
                "--tls.layout",
                "incoming",
                "--tls.cycle.time",
                "90",
                "--tls.yellow.time",
                "4",
                "--tls.allred.time",
                "2",
                "--aggregate-warnings",
                "2147483647",
            ],
            timeout=600,
        )
        if network_digest(source.read_bytes()) != network_digest(
            (wd / "detail.net.xml").read_bytes()
        ):
            raise ValueError("Expanded warning conversion changed road network")
        log = (wd / "netconvert.log").read_bytes()
    net = ET.parse(source).getroot()
    before = lengths(net)
    details = audit_turns(g, net, log)
    details["expanded_log"] = expanded
    return net, before, details


def simulate(r, i, lock):
    job = trial(r, i)
    if r["split"] not in ("train", "validation"):
        raise ValueError("Protected split")
    folder = RUNS / r["id"]
    folder.mkdir(exist_ok=True, parents=True)
    receipt = folder / f"{i}.json"
    target = folder / f"{i}.zip"
    meta = json.loads(paths(r)[0].read_bytes())
    spec = dict(job, lock=lock, graph=meta["graph"])
    if receipt.exists():
        info = json.loads(receipt.read_bytes())
        if any(info[k] != v for k, v in spec.items()) or d.sha(target) != info["sha"]:
            raise ValueError("Receipt drift")
        return info
    t = time.monotonic()
    g, domain = read_graph(r, meta)
    with TemporaryDirectory(dir=folder) as tmp:
        wd = Path(tmp)
        offers = sample(domain, r["pattern"], job["seed"], job["offered"])
        rows, info = prepare(g, offers, 500, r["policy"], wd)
        if not info:
            raise ValueError("No routed requests")
        net, (old, new, turns, floors), audit = audit_conversion(g, wd, r["policy"])
        drivers = ET.parse(wd / "drivers.xml").getroot()
        for row in rows:
            if row["status"] == "pending":
                row["status"] = "unfinished"
        expected = remap(drivers, rows, old, new, turns)
        for obj, name in ((net, "base.net.xml"), (drivers, "drivers.xml")):
            ET.ElementTree(obj).write(wd / name, encoding="utf-8")
        cut = horizon(offers)
        end = cut + 1800
        args = arguments(offers.driver)
        j = args.index("-a")
        del args[j : j + 2]
        args[args.index("--end") + 1] = str(end)
        stats = run(wd, "sumo", args, timeout=1800)
        scores = measure(wd, rows, expected, cut, end)
        table(wd / "ledger.csv", rows)
        result = dict(
            spec,
            **scores,
            audit=audit,
            cut=cut,
            end=end,
            floors=floors,
            seconds=stats["seconds"],
            conversion=info["conversion_warnings"],
            warnings=stats["warnings"],
            routed=len(expected),
            arguments=args,
            ledger_sha=d.sha(wd / "ledger.csv"),
            elapsed=time.monotonic() - t,
            network=d.sha(wd / "base.net.xml"),
            drivers=d.sha(wd / "drivers.xml"),
        )
        (wd / "result.json").write_text(json.dumps(result, allow_nan=False))
        archive = wd / "trial.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for name in (
                "ledger.csv",
                "result.json",
                "summary.xml",
                "stats.xml",
                "drivers.xml",
                "trips.xml",
                "netconvert.log",
                "sumo.log",
            ):
                z.write(wd / name, name)
        load(archive, spec)
        archive.replace(target)
        result["sha"] = d.sha(target)
        save(receipt, result)
        return result
