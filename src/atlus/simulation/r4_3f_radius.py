"""Matched SUMO reruns with explicit corner radius for all triangular streets."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import io
import json
import shutil
import zipfile
import xml.etree.ElementTree as ET
from .r4_3f import (
    REPORT,
    ROOT,
    version,
    verify,
    folder,
    pair,
    scenarios,
    edit_scenario,
    settings,
    digest,
    dump,
    table,
    sha,
    read,
    registry,
    Domain,
    sample,
    jobs,
)
from .net_v2 import write_plain, run, audit_network
from .r4_3d_run import audit, load, collect, summarize, specification
from .r4_3d_review import quarantined

RADIUS = 6
PROTOCOL = REPORT / "r4_3f_radius_protocol.md"


def recipe():
    return dict(parent=version(), radius=RADIUS, code=sha(Path(__file__)), protocol=sha(PROTOCOL))


def location(r):
    return ROOT / ("radius-" + digest(recipe())[:16]) / str(r["group"])


def features(s):
    return dict(**settings(s.policy), node_radius_m=RADIUS)


def network(s, f):
    g, p = s.graph, s.policy
    write_plain(g, p, f)
    xml = ET.parse(f / "nodes.xml")
    for node in xml.iter("node"):
        node.set("radius", str(RADIUS))
    xml.write(f / "nodes.xml", encoding="utf-8")
    info = run(
        f,
        "netconvert",
        [
            "-n",
            "nodes.xml",
            "-e",
            "edges.xml",
            "-x",
            "connections.xml",
            "-o",
            "base.net.xml",
            "--precision",
            "5",
            "--xml-validation",
            "never",
            "--tls.layout",
            "incoming",
            "--tls.cycle.time",
            str(p.cycle),
            "--tls.yellow.time",
            "4",
            "--tls.allred.time",
            "2",
        ],
        timeout=600,
    )
    if audit_network(g, p, f / "base.net.xml"):
        raise ValueError("Unexpected signal")
    return info["warnings"]


def rerun(stage, net, original, spec, warnings):
    with zipfile.ZipFile(original) as z:
        original_result = json.loads(z.read("result.json"))
        rows = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
        z.extract("drivers.xml", stage)
    if sha(stage / "drivers.xml") != original_result["drivers_sha"]:
        raise ValueError("Drivers changed")
    for row in rows:
        if row["status"] in ("arrived", "unfinished", "not_inserted"):
            row.update(status="pending", depart=-1, arrival=-1)
        for key in ("distance", "walk_start", "walk_end"):
            if row[key] != "":
                row[key] = float(row[key])
        row["id"] = int(row["id"])
        row["scheduled"] = int(row["scheduled"])
    for name in ("netconvert.log", "base.net.xml", "nodes.xml"):
        shutil.copyfile(net / name, stage / name)
    end = original_result["horizon"]
    args = original_result["arguments"]
    stats = run(stage, "sumo", args, timeout=1800)
    collect(rows, stage, end)
    totals = summarize(rows)
    if totals.pop("offered") != spec["offered"]:
        raise ValueError("Request count drift")
    table(stage / "ledger.csv", rows)
    result = dict(
        **spec,
        **totals,
        conversion_warnings=warnings,
        network_sha=sha(stage / "base.net.xml"),
        drivers_sha=sha(stage / "drivers.xml"),
        horizon=end,
        driver=original_result["driver"],
        seconds=stats["seconds"],
        warnings=stats["warnings"],
        arguments=args,
        ledger_sha=sha(stage / "ledger.csv"),
        original=original_result["key"],
    )
    dump(stage / "result.json", result)
    path = stage / (spec["key"] + ".zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for name in (
            "result.json",
            "ledger.csv",
            "base.net.xml",
            "drivers.xml",
            "trips.xml",
            "stats.xml",
            "netconvert.log",
            "sumo.log",
            "summary.xml",
            "nodes.xml",
        ):
            z.write(stage / name, name)
    return path


def checked(r):
    f = location(r)
    meta = json.loads((f / "verified.json").read_bytes())
    rows = read(f / "cases.csv")
    cells = {(int(x["offered"]), int(x["seed"]), x["role"]) for x in rows}
    if (
        meta["row"] != r
        or meta["version"] != recipe()
        or len(rows) != 12
        or cells != {(n, s, k) for n, s in jobs(r) for k in ("parent", "child")}
        or any(
            x["graph"] != r[x["role"]] or meta["files"][x["key"] + ".zip"] != x["archive"]
            for x in rows
        )
        or any(sha(f / k) != v for k, v in meta["files"].items())
    ):
        raise ValueError("Revised group mismatch")
    return rows


def execute(r):
    old = verify(r)
    f = location(r)
    if (f / "verified.json").exists():
        checked(r)
        return "cached"
    f.mkdir(parents=True, exist_ok=True)
    a, b = pair(r)
    p = next(scenarios(a))
    q = edit_scenario(p, b)
    shutil.copyfile(folder(r) / "graphs.json", f / "graphs.json")
    dump(f / "controls.json", {digest(features(s)): features(s) for s in (p, q)})
    results = []
    for role, s in [("parent", p), ("child", q)]:
        with TemporaryDirectory(dir=f) as tmp:
            net = Path(tmp)
            warnings = network(s, net)
            for x in old:
                if x["role"] != role:
                    continue
                n, seed = int(x["offered"]), int(x["seed"])
                spec = specification(r, s, "inbound", n, seed)
                if x["key"] != spec.pop("key"):
                    raise ValueError("Source case mismatch")
                spec.update(protocol=digest(recipe()), controls=digest(features(s)))
                spec["key"] = digest(spec)
                path = f / (spec["key"] + ".zip")
                offers = sample(Domain.square(r["km"]), "inbound", seed, n)
                with TemporaryDirectory(dir=f) as temp:
                    stage = Path(temp)
                    new = (
                        path
                        if path.exists()
                        else rerun(stage, net, folder(r) / (x["key"] + ".zip"), spec, warnings)
                    )
                    result = load(new, spec)
                    if result["original"] != x["key"] or result["network_sha"] != sha(
                        net / "base.net.xml"
                    ):
                        raise ValueError("Revised inputs changed")
                    runtime = result["warnings"]
                    check = quarantined if runtime else audit
                    row = check(new, spec, s, offers, stage)[0]
                    if row["drivers"] != x["drivers"]:
                        raise ValueError("Route mismatch")
                    if new != path:
                        new.replace(path)
                    results.append(dict(role=role, runtime=runtime, **row))
    table(f / "cases.csv", results)
    files = {x["key"] + ".zip": x["archive"] for x in results}
    files.update({k: sha(f / k) for k in ("graphs.json", "controls.json", "cases.csv")})
    dump(f / "verified.json", dict(row=r, version=recipe(), files=files))
    return (
        "review" if any(int(x["warnings"]) + int(x["runtime"]) for x in checked(r)) else "verified"
    )


if __name__ == "__main__":
    tasks = [r for r in registry() if r["family"] == "triangular"]
    with ProcessPoolExecutor(3) as pool:
        ready = [r for r in tasks if (folder(r) / "verified.json").exists()]
        for r, status in zip(ready, pool.map(execute, ready), strict=True):
            print(r["group"], status, flush=True)
    print("Outstanding original groups", len(tasks) - len(ready))
