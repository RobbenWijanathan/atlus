"""Exploratory positive control selected after the light-load panel, outside primary tests."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .r4_panel import ROOT, plan, execute, REPORT, table
from .r4_verify import replay
from .r4_2b_analysis import contrast


def main():
    jobs = [
        dict(r, seed=s, radius=500)
        for r in plan()
        for s in range(47001, 47009)
        if r["pilot"] and r["km"] == 2.5 and r["family"] == "branch"
    ]
    if len(jobs) != 16:
        raise ValueError("Expected two loads and eight fresh banks")
    table(REPORT / "r4_2b_stress_plan.csv", jobs)
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(execute, jobs))
    pairs = {}
    for r in rows:
        stream, scores, loss = replay(ROOT, {k: str(v) for k, v in r.items()})
        if r["coverage"] != 1 or r["routed"] != r["offered"] or r["warnings"]:
            raise ValueError("Review accessibility or SUMO warnings")
        r.update(loss, prefix125=scores[:125].mean(), completion=r["arrived"] / r["offered"])
        pairs[r["seed"], r["offered"]] = (stream[:125], r)
    for s in range(47001, 47009):
        np.testing.assert_array_equal(pairs[s, 125][0], pairs[s, 2000][0])
    table(REPORT / "r4_2b_stress.csv", rows)
    for k in ("points", "prefix125", "completion", "insertion_loss", "incomplete_loss"):
        low, high = [
            np.array([pairs[s, n][1][k] for s in range(47001, 47009)]) for n in (125, 2000)
        ]
        result = contrast(k, low, high)
        print(
            k,
            *(
                round(result[field], 4)
                for field in ("before", "after", "delta", "lower", "upper", "negative")
            ),
        )


if __name__ == "__main__":
    main()
