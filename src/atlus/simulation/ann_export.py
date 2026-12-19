"""Verify the new SUMO ledger, combine with audited pilots, and publish one development bundle."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from atlus.data import file_hash, write_json
from .acquire_ann import OUT, design
from .ann_inputs import members
from .assess_geometry import read
from .audit_repetitions import audit_bank
from .geometry import REPORT, catalog, table
from .reliability import components
from .repeat_inbound import BANKS, LOADS, engines, OUT as PILOT

BUNDLE = OUT / "atlus_inbound_v1.npz"


def audit_city(item):
    city, sha = item
    root = OUT / city
    expected = dict(graph=sha, network=file_hash(root / "base.net.xml"))
    if (
        json.loads((root / "sources.json").read_bytes()) != expected
        or len(list(root.glob("*/result.json"))) != 20
    ):
        raise ValueError("Network or cell count changed for " + city)
    return [r for b in BANKS for r in audit_bank(root, b)]


def targets(ids, runs):
    index = {(r["city_id"], int(r["load"]), int(r["bank"]), int(r["engine"])): r for r in runs}
    keys = [(c, n, b, d) for c in ids for n in LOADS for b in BANKS for d in engines(b)]
    if set(keys) != set(index) or len(keys) != len(runs):
        raise ValueError("Missing, foreign or duplicated run")
    values = []
    for k in keys:
        r = index[k]
        backlog = (int(r["running"]) + int(r["waiting"])) / k[1]
        score = float(r["points"])
        if backlog != float(r["backlog"]) or not 0 <= backlog <= 1 or not 0 <= score <= 100:
            raise ValueError("Invalid run " + str(k))
        values.append((score, backlog))
    return np.asarray(values).reshape(len(ids), 2, 5, 2, 2)


def export():
    plan = design()
    if (
        json.loads((OUT / "design.json").read_bytes()) != plan
        or any(OUT.rglob("*.error.json"))
        or len(read(OUT / "coverage.csv")) != 1020
    ):
        raise ValueError("Acquisition incomplete or changed")
    hashes = {r["city_id"]: r["graph_sha256"] for r in catalog()}
    rows = members()
    ids = [r["city_id"] for r in rows]
    old = json.loads((PILOT / "design.json").read_bytes())
    if (
        old["cities"] != sorted(set(ids) - set(plan["cities"]))
        or any(old[k] != plan[k] for k in ("banks", "loads"))
        or any(plan["files"][k] != v for k, v in old["files"].items())
        or old["protocol"] != file_hash(REPORT / "reliability_protocol.md")
    ):
        raise ValueError("Pilot version mismatch")
    with np.load(OUT / "inputs.npz", allow_pickle=False) as f:
        data = dict(f)
    for key, expected in dict(
        city=ids,
        graph_hash=[hashes[c] for c in ids],
        split=plan["split"],
        group=[r["group"] for r in rows],
        role=[r["role"] for r in rows],
        fold=[int(r["outer_fold"] or 0) for r in rows],
    ).items():
        if not np.array_equal(data[key], expected):
            raise ValueError("Feature manifest mismatch " + key)
    with ProcessPoolExecutor(4) as pool:
        runs = [
            r
            for batch in pool.map(audit_city, [(c, hashes[c]) for c in plan["cities"]])
            for r in batch
        ]
    matrix = targets(ids, runs + read(REPORT / "reliability_runs.csv"))
    points, backlog = matrix[..., 0], matrix[..., 1]
    estimates = [
        dict(
            city_id=c, load=n, **components(points[i, j]), severe_rate=(backlog[i, j] >= 0.1).mean()
        )
        for i, c in enumerate(ids)
        if c in plan["cities"]
        for j, n in enumerate(LOADS)
    ]
    table(REPORT / "ann_block_01_runs.csv", runs)
    table(REPORT / "ann_block_01_estimates.csv", estimates)
    np.savez_compressed(
        BUNDLE,
        **data,
        points=points,
        backlog=backlog,
        loads=LOADS,
        banks=BANKS,
        engines=[engines(b) for b in BANKS],
    )
    sources = [
        OUT / "design.json",
        PILOT / "design.json",
        REPORT / "geometry_static.csv",
        REPORT / "reliability_runs.csv",
        REPORT / "ann_block_01_runs.csv",
        OUT / "inputs.npz",
        BUNDLE,
    ]
    write_json(OUT / "manifest.json", {str(p): file_hash(p) for p in sources})
    print(len(runs), "new verified runs,", len(ids), "maps", file_hash(BUNDLE))


if __name__ == "__main__":
    export()
