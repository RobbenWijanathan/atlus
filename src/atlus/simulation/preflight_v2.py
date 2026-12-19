"""Development-only preflight. No SUMO traffic simulation or fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from .demand_v2 import probes, requests
from .graph_v2 import from_catalog
from .plan_inbound_v2 import REPORT, SPLIT, design, read
from .policy_v2 import realize
from .routing_v2 import assign
from .tiles import catalog
from .geometry import table


def inspect(job):
    row, seeds = job
    result = dict(
        city_id=row["city_id"],
        graph="",
        roads=0,
        arcs=0,
        turns=0,
        signals=0,
        restricted=0,
        major=0,
        requests=0,
        probes=0,
        served=0,
        changed=0,
        lost=0,
        error="",
    )
    try:
        g = from_catalog(row)
        a = realize(g, "SFA")
        r = realize(g, "SHR")
        result.update(
            graph=g.digest,
            roads=len(g.roads),
            arcs=len(g.arcs),
            turns=len(g.movements),
            signals=len(a.layout.signals),
            restricted=r.movement_mask.count(False),
            major=sum(a.layout.major),
        )
        for seed in seeds:
            bank = requests(g, "inbound", seed)
            result["requests"] += len(bank.trips)
        probe = probes(g, "inbound")
        result["probes"] = len(probe.trips)
        base = assign(g, a.movement_mask, probe)
        limited = assign(g, r.movement_mask, probe)
        for route, alt in zip(base.routes, limited.routes):
            if alt and (not route or alt.metres < route.metres - 1e-7):
                raise ValueError("Prohibiting movements shortened path")
            result["served"] += int(route is not None)
            result["changed"] += int(route != alt)
            result["lost"] += int(route is not None and alt is None)
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def jobs():
    seeds = {}
    for r in design(read(SPLIT)):
        seeds.setdefault(r["city_id"], {})[r["bank"]] = r["request_seed"]
    jobs = [
        (r, tuple(seeds[r["city_id"]][i] for i in (1, 2)))
        for r in catalog()
        if r["city_id"] in seeds
    ]
    if len(jobs) != 102:
        raise ValueError("Missing planned map")
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(inspect, jobs()))
    table(REPORT / "ann_v2_static.csv", rows)
    print(sum(not r["error"] for r in rows), "of", len(rows), "static audits passed")
    if any(r["error"] for r in rows):
        raise SystemExit(1)
