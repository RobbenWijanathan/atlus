"""One worker owns a whole pair. Checkpoints are per case, then per complete pair."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import io
import json
import time
import zipfile

import numpy as np

from .r4_3d_design import (
    ROOT,
    REPORT,
    registry,
    restore,
    version,
    settings,
    sha,
    digest,
    dump,
    table,
)
from .r4_3c_corrected import (
    prepare,
    Domain,
    sample,
    horizon,
    arguments,
    run,
    collect,
    summarize,
    load,
)
from .r4_3c_audit import check_raw, measures, route_check, audit_network, replay, verifier
from .r4_3b_calibration import calibration
from .r4_p3_controls import phase_keys


@lru_cache(None)
def source():
    return {
        **version(),
        **verifier(),
        **{k: sha(Path(__file__).with_name(k + ".py")) for k in ("r4_3d_run", "r4_3b_calibration")},
    }


def jobs(r):
    seed = 810000 + 2 * r["index"]
    for s in (seed, seed + 1):
        for n in (125, 2000):
            yield "inbound", n, s, 0
    if r["alternative"]:
        for control in (0, 1):
            yield r["pattern"], 2000, seed, control


def specification(r, s, w, n, seed):
    spec = dict(
        protocol=digest(source()),
        graph=s.graph.digest,
        controls=digest(settings(s.policy)),
        km=r["km"],
        workload=w,
        offered=n,
        seed=seed,
        radius=500,
        coverage_status="closed",
    )
    return dict(key=digest(spec), **spec)


def simulate(spec, s, offers, folder):
    g, p = s.graph, s.policy
    end = horizon(offers)
    rows, info = prepare(g, offers, spec["radius"], p, folder)
    if not info:
        raise ValueError("No routed exposure")
    args = arguments(offers.driver)
    j = args.index("-a")
    del args[j : j + 2]
    args[args.index("--end") + 1] = str(end)
    stats = run(folder, "sumo", args, timeout=1800)
    collect(rows, folder, end)
    scores = summarize(rows)
    table(folder / "ledger.csv", rows)
    result = {
        **spec,
        **info,
        **scores,
        "horizon": end,
        "driver": offers.driver,
        "seconds": stats["seconds"],
        "warnings": stats["warnings"],
        "arguments": args,
        "ledger_sha": sha(folder / "ledger.csv"),
    }
    dump(folder / "result.json", result)
    path = folder / (spec["key"] + ".zip")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for name in (
            "result.json",
            "ledger.csv",
            "base.net.xml",
            "trips.xml",
            "drivers.xml",
            "stats.xml",
            "netconvert.log",
            "sumo.log",
            "summary.xml",
        ):
            z.write(folder / name, name)
    return path


def audit(path, spec, s, ref, folder):
    result = load(path, spec)
    if result["warnings"] or result["driver"] != ref.driver or result["horizon"] != horizon(ref):
        raise ValueError("Runtime warning, seed or timing drift")
    attrs = {k: str(v) for k, v in spec.items()}
    paired, _, _ = replay(path.parent, dict(attrs, points=result["points"]))
    expected = np.column_stack(
        (ref.xy.reshape(-1, 4) / spec["km"], ref.scheduled, ref.speeds, ref.strata)
    )
    np.testing.assert_allclose(paired, expected, rtol=0, atol=1e-8)
    with zipfile.ZipFile(path) as z:
        for name, k in [("base.net.xml", "network_sha"), ("drivers.xml", "drivers_sha")]:
            z.extract(name, folder)
            if sha(folder / name) != result[k]:
                raise ValueError("Network or vehicle file drift")
        phases = audit_network(s.graph, s.policy, folder / "base.net.xml")
        route_check(z.read("drivers.xml"), s.graph, s.policy)
        records = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
        if Counter(r["status"] for r in records) != result["counts"]:
            raise ValueError("Incorrect status")
        check_raw(z, records, result["horizon"])
        warnings = [
            x for x in z.read("netconvert.log").decode().splitlines() if x.startswith("Warning:")
        ]
    row = dict(
        **spec,
        **measures(records),
        backlog_share=result["backlog_share"],
        horizon=result["horizon"],
        archive=sha(path),
        drivers=result["drivers_sha"],
        mask=digest(s.policy.movement_mask),
        warnings=len(warnings),
        other_warnings=sum("turning radius" not in x for x in warnings),
    )
    return row, phase_keys(s.graph, phases)


def location(r):
    return ROOT / ("pair-%03d" % r["index"]) / digest([r, source()])


def complete(r, folder):
    marker = folder / "verified.json"
    if not marker.exists():
        return False
    meta = json.loads(marker.read_bytes())
    return (
        meta["row"] == r
        and meta["source"] == source()
        and len(meta["archives"]) == 2 * len(list(jobs(r)))
        and all(
            (folder / k).is_file() and sha(folder / k) == h
            for k, h in {**meta["archives"], **meta["files"]}.items()
        )
    )


def execute(r):
    folder = location(r)
    folder.mkdir(parents=True, exist_ok=True)
    if complete(r, folder):
        return "cached"
    pairs = restore(r)
    graphs = {s.graph.digest: asdict(s.graph) for s in pairs[0]}
    controls = {digest(settings(s.policy)): settings(s.policy) for pair in pairs for s in pair}
    dump(folder / "graphs.json", graphs)
    dump(folder / "controls.json", controls)
    results = []
    domain = Domain.square(r["km"])
    routes = {}
    for w, n, seed, control in jobs(r):
        if n not in calibration(domain, w).loads:
            raise ValueError("Unregistered demand")
        offers = sample(domain, w, seed, n)
        parent, child = pairs[control]
        excluded = {child.graph.nodes[i] for i in child.changed}
        for role, s in zip(("parent", "child"), (parent, child)):
            spec = specification(r, s, w, n, seed)
            dest = folder / (spec["key"] + ".zip")
            with TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)
                path = dest if dest.exists() else simulate(spec, s, offers, stage)
                row, phases = audit(path, spec, s, offers, stage)
                if path != dest:
                    path.replace(dest)
            route_key = (s.graph.digest, w, n, seed, row["mask"])
            if routes.setdefault(route_key, row["drivers"]) != row["drivers"]:
                raise ValueError("Route mismatch")
            unchanged = {k: v for k, v in phases.items() if k[0] not in excluded}
            if role == "parent":
                before = unchanged
            elif before != unchanged:
                raise ValueError("Inherited phase drift")
            results.append(dict(group=r["index"], split=r["split"], role=role, rule=s.rule, **row))
    archives = {x["key"] + ".zip": x["archive"] for x in results}
    if len(archives) != len(results):
        raise ValueError("Duplicate effective cases")
    table(folder / "cases.csv", results)
    dump(
        folder / "verified.json",
        dict(
            row=r,
            source=source(),
            archives=archives,
            files={k: sha(folder / k) for k in ("graphs.json", "controls.json", "cases.csv")},
        ),
    )
    return "review" if any(x["warnings"] for x in results) else "clean"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--block", type=int, choices=range(1, 6))
    args = parser.parse_args()
    rows = [r for r in registry() if not args.block or r["block"] == args.block]
    ROOT.mkdir(exist_ok=True, parents=True)
    # Interleave widths, families and edit types in each block.
    rows.sort(key=lambda r: (r["block"], (r["index"] * 19) % 48))
    states = {}
    start = time.time()
    dump(
        ROOT / ("progress-%s.json" % (args.block or "all")),
        dict(start=start, updated=start, states=states, counts={}, total=len(rows)),
    )
    with ProcessPoolExecutor(args.workers) as pool:
        queue = {pool.submit(execute, r): r for r in rows}
        for task in as_completed(queue):
            r = queue[task]
            try:
                state = task.result()
            except Exception as exc:
                state = "failed"
                dump(location(r) / "failure.json", dict(error=repr(exc), row=r))
                print(r["index"], repr(exc), flush=True)
            states[str(r["index"])] = state
            counts = dict(Counter(states.values()))
            dump(
                ROOT / ("progress-%s.json" % (args.block or "all")),
                dict(
                    start=start, updated=time.time(), states=states, counts=counts, total=len(rows)
                ),
            )
            if len(states) % 8 == 0 or len(states) == len(rows):
                print(len(states), counts, flush=True)
    if "failed" in states.values():
        raise RuntimeError("Review failed groups. Verified groups can be reused.")


if __name__ == "__main__":
    main()
