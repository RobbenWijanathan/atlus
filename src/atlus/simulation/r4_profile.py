"""Complete factorial service profile and bank-level uncertainty diagnostics."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import math
from pathlib import Path
import numpy as np
from .ann_v2_bundle import dump
from .r4_demand import BANDS, DENSITIES, Domain
from .r4_score import integrate
from .r4_simulation import simulate
from .r4_layouts import Design, build, POLICIES, REPORT, table

ROOT = Path("dataset/outputs/r4-profile")


def profile(cases, seeds, workloads=tuple(BANDS)):
    """Require all factor cells. Report estimates separately from precision certification."""
    cases = list(cases)
    seeds = tuple(seeds)
    summary = integrate(cases, seeds, workloads)
    summary["sensitivity"] = {
        str(c): integrate(cases, seeds, workloads, c)["estimate"] for c in (3, 5)
    }
    summary["bank_estimates"] = []
    for seed in seeds:
        bank = [r for r in cases if r["seed"] == seed]
        if all(r["offered"] > 0 for r in bank):
            summary["bank_estimates"].append(integrate(bank, [seed], workloads)["estimate"])
    values = summary["bank_estimates"]
    summary["bank_se"] = (
        float(np.std(values, ddof=1)) / math.sqrt(len(values))
        if len(values) == len(seeds) > 1
        else None
    )
    summary["graph"] = cases[0]["graph"]
    summary["protocol"] = cases[0]["protocol"]
    summary["domain"] = cases[0]["domain"]
    summary["seeds"] = seeds
    summary["offered"] = sum(r["offered"] for r in cases)
    summary["runs"] = len(cases)
    # R4 reports this at a common elapsed time after demand ends. The share
    # includes long trips still travelling normally and is not a deadlock label.
    summary["backlog_risk_4200"] = {}
    for load in DENSITIES:
        exposed = [r for r in cases if r["density"] == load and r["offered"]]
        summary["backlog_risk_4200"][str(load)] = (
            sum(10 * r["backlog_4200"] >= r["offered"] for r in exposed) / len(exposed)
            if len(exposed) == len(seeds) * len(workloads) * len(POLICIES)
            else None
        )
    return summary


def initialize(graph, domain, root):
    global _inputs
    _inputs = graph, domain, root


def evaluate(args):
    graph, domain, root = _inputs
    seed, w, p, d = args
    return simulate(graph, domain, w, seed, p, root, density=d)


def run_profile(graph, domain, seeds, root, workers=2, center_free=False):
    workloads = tuple(BANDS)[: 3 if center_free else 4]
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Declare distinct request banks")
    jobs = product(seeds, workloads, POLICIES, DENSITIES)
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(graph, domain, root)
    ) as pool:
        cases = list(pool.map(evaluate, jobs))
    return profile(cases, seeds, workloads), cases


def main():
    # Development integration sentinel. No inference about generalization.
    g = build(Design("grid", 5, 2.5))
    summary, cases = run_profile(g, Domain.square(2.5), (45001, 45002), ROOT)
    dump(REPORT / "r4_profile.json", summary)
    fields = (
        "key",
        "seed",
        "workload",
        "policy",
        "density",
        "offered",
        "routed",
        "coverage",
        "horizon",
        "points",
        "conditional_service",
        "backlog_4200",
        "cleared_share",
        "late_arrivals",
    )
    table(REPORT / "r4_profile.csv", [{k: r[k] for k in fields} for r in cases])
    print(summary)


if __name__ == "__main__":
    main()
