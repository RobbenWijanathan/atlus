"""Replicate the earlier 10 km ring vs mesh comparison with fresh banks."""

from concurrent.futures import ProcessPoolExecutor
from .r4_panel import plan, execute, REPORT, table
from .r4_2b import SEEDS


def jobs():
    return [
        dict(r, seed=s, radius=radius)
        for r in plan()
        if r["pilot"] and r["km"] == 10 and r["family"] in ("ring", "mesh")
        for s in SEEDS
        for radius in (250, 500, 1000)
    ]


if __name__ == "__main__":
    rows = jobs()
    if len(rows) != 48:
        raise ValueError("Expected two families, eight banks and three radii")
    table(REPORT / "r4_2b_radius_plan.csv", rows)
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(execute, rows))
    table(REPORT / "r4_2b_radius.csv", results)
