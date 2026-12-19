"""Predeclared scale panel. Default execution is the bounded 36-case engineering subset."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from .scale_layouts import INPUT, materialize, resize, compile_graph, Frame, REPORT, table
from .plan_inbound_v2 import POLICIES, read
from .r4_demand import Domain
from .r4_simulation import simulate

ROOT = Path("dataset/outputs/r4-scale")
SEEDS = (44001, 44002)


def plan():
    rows = []
    for r in read(REPORT / "scale_layouts.csv"):
        km = float(r["width_km"])
        if r["geometry_check"] != "pass":
            raise ValueError("Invalid scale sibling")
        for seed in SEEDS:
            for code in POLICIES:
                for rule in ("shared",) if km == 10 else ("fixed", "density"):
                    rows.append(
                        dict(
                            parent=r["parent"],
                            family=r["family"],
                            graph=r["graph"],
                            km=km,
                            seed=seed,
                            policy=code,
                            rule=rule,
                            offered=2000 if rule == "fixed" else int(20 * km**2),
                            pilot=int(
                                r["parent"].endswith("-sparse-low-1")
                                and code == "PFA"
                                and seed == SEEDS[0]
                            ),
                        )
                    )
    if len({(r["graph"], r["seed"], r["policy"], r["rule"]) for r in rows}) != 6912:
        raise ValueError("Incomplete scale registry")
    return rows


def execute(r):
    record = json.loads((INPUT / (r["parent"] + ".json")).read_bytes())
    km = r["km"]
    graph = compile_graph(resize(materialize(record, "parent"), km / 10), Frame(half_m=km * 500))
    if graph.digest != r["graph"]:
        raise ValueError("Changed parent")
    load = dict(fixed=2000) if r["rule"] == "fixed" else dict(density=20)
    out = simulate(
        graph,
        Domain.square(km),
        "inbound",
        r["seed"],
        r["policy"],
        ROOT,
        radius=r.get("radius", 500),
        **load,
    )
    if out["offered"] != r["offered"]:
        raise ValueError("Exposure mismatch")
    return dict(
        **r,
        **{
            k: out[k]
            for k in (
                "key",
                "protocol",
                "horizon",
                "points",
                "coverage",
                "routed",
                "conditional_service",
                "backlog_share",
                "cleared_share",
                "late_arrivals",
                "distance_weighted",
            )
        },
        seconds=out.get("seconds", 0),
        warnings=out.get("warnings", 0),
        conversion_warnings=out.get("conversion_warnings", 0),
        **{
            k: out["counts"].get(k, 0)
            for k in (
                "arrived",
                "unsnappable",
                "no_path",
                "coincident",
                "unfinished",
                "not_inserted",
            )
        },
    )


def radius_sensitivity():
    jobs = [
        dict(r, radius=radius)
        for r in plan()
        if r["pilot"] and r["km"] == 10
        for radius in (250, 500, 1000)
    ]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(execute, jobs))
    table(REPORT / "r4_radius.csv", rows)


def main():
    rows = plan()
    table(REPORT / "r4_scale_plan.csv", rows)
    pilot = [r for r in rows if r["pilot"]]
    if len(pilot) != 36:
        raise ValueError("Unexpected pilot size")
    results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(execute, pilot):
            results.append(result)
            print(
                len(results),
                result["parent"],
                result["km"],
                result["rule"],
                result["points"],
                flush=True,
            )
    if len({r["protocol"] for r in results}) != 1:
        raise ValueError("Mixed protocols")
    table(REPORT / "r4_scale_pilot.csv", results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--radius-check", action="store_true")
    if parser.parse_args().radius_check:
        radius_sensitivity()
    else:
        main()
