"""Complete flagged groups without admitting them to the primary cohort."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import io
import json
import shutil
import zipfile
import numpy as np

from .r4_3d_run import (
    location,
    restore,
    registry,
    source,
    sha,
    dump,
    table,
    specification,
    jobs,
    Domain,
    sample,
    simulate,
    audit,
    complete,
    load,
    horizon,
    replay,
    route_check,
    check_raw,
    audit_network,
    phase_keys,
    measures,
    digest,
)


def quarantined(path, spec, s, offers, folder):
    result = load(path, spec)
    if result["driver"] != offers.driver or result["horizon"] != horizon(offers):
        raise ValueError("Timing or driver drift")
    attrs = {k: str(v) for k, v in spec.items()}
    paired, _, _ = replay(path.parent, dict(attrs, points=result["points"]))
    expected = np.column_stack(
        (offers.xy.reshape(-1, 4) / spec["km"], offers.scheduled, offers.speeds, offers.strata)
    )
    np.testing.assert_allclose(paired, expected, rtol=0, atol=1e-8)
    with zipfile.ZipFile(path) as z:
        runtime = [x for x in z.read("sumo.log").decode().splitlines() if x.startswith("Warning:")]
        if (
            len(runtime) != result["warnings"]
            or not runtime
            or any("performs emergency braking" not in x for x in runtime)
        ):
            raise ValueError(("Unclassified runtime warning", runtime[:2]))
        for name, k in [("base.net.xml", "network_sha"), ("drivers.xml", "drivers_sha")]:
            z.extract(name, folder)
            if sha(folder / name) != result[k]:
                raise ValueError("Network or vehicle drift")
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
    return row, phase_keys(s.graph, phases), runtime


def review(r):
    origin = location(r)
    failed = json.loads((origin / "failure.json").read_bytes())
    if failed["row"] != r or "Runtime warning, seed or timing drift" not in failed["error"]:
        raise ValueError("Only known runtime warning replays are supported")
    folder = origin / "review"
    if complete(r, folder):
        return
    folder.mkdir(exist_ok=True)
    pairs = restore(r)
    for name in ("graphs.json", "controls.json"):
        shutil.copyfile(origin / name, folder / name)
    results, events, routes = [], {}, {}
    for w, n, seed, control in jobs(r):
        ref = sample(Domain.square(r["km"]), w, seed, n)
        parent, child = pairs[control]
        excluded = {child.graph.nodes[i] for i in child.changed}
        for role, s in zip(("parent", "child"), (parent, child)):
            spec = specification(r, s, w, n, seed)
            dest = folder / (spec["key"] + ".zip")
            with TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)
                path = next(
                    (
                        p
                        for p in (dest, origin / dest.name, origin / "investigate" / dest.name)
                        if p.exists()
                    ),
                    None,
                )
                if path is None:
                    path = simulate(spec, s, ref, stage)
                if load(path, spec)["warnings"]:
                    row, phases, lines = quarantined(path, spec, s, ref, stage)
                    events[row["key"]] = lines
                else:
                    row, phases = audit(path, spec, s, ref, stage)
                if path != dest:
                    shutil.copyfile(path, stage / "checked")
                    (stage / "checked").replace(dest)
            route_key = (s.graph.digest, w, n, seed, row["mask"])
            if routes.setdefault(route_key, row["drivers"]) != row["drivers"]:
                raise ValueError("Route drift")
            stable = {k: v for k, v in phases.items() if k[0] not in excluded}
            if role == "parent":
                before = stable
            elif stable != before:
                raise ValueError("Phase drift")
            results.append(dict(group=r["index"], split=r["split"], role=role, rule=s.rule, **row))
    if not events:
        raise ValueError("Warning did not reproduce")
    table(folder / "cases.csv", results)
    dump(folder / "events.json", events)
    dump(
        folder / "verified.json",
        dict(
            row=r,
            source=source(),
            review=sha(Path(__file__)),
            archives={x["key"] + ".zip": x["archive"] for x in results},
            files={
                k: sha(folder / k)
                for k in ("graphs.json", "controls.json", "cases.csv", "events.json")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("indices", type=int, nargs="+")
    rows = registry()
    for i in parser.parse_args().indices:
        review(rows[i])
        print(i, "retained only for review", flush=True)
