"""Test whether pilot conclusions change with scoring conventions, without refitting."""

from itertools import combinations
import numpy as np
from scipy.stats import spearmanr

from .assess_geometry import read
from .geometry import BANDS, REPORT, ROOT, table


def utilities(distance, elapsed, speed, limit):
    if speed <= 0 or limit <= 1:
        raise ValueError("Reference and budget must be positive with limit >1")
    ratio = elapsed * speed / (0.06 * distance)
    return 100 * np.clip((limit - ratio) / (limit - 1), 0, 1)


def summarize(cities, cases):
    """Compare rankings within one load over the same city set."""
    reference = cases["base"]
    rows = []
    for name, values in cases.items():
        # For quartile checks avoid artificial rank changes due to exact ties.
        moved = np.zeros(len(cities), bool)
        for q in (0.25, 0.75):
            moved |= (reference >= np.quantile(reference, q)) != (values >= np.quantile(values, q))
        rows.append(
            dict(
                assumption=name,
                cities=len(cities),
                rho=round(float(spearmanr(reference, values).statistic), 5),
                shifted=int(sum(moved)),
                median_points=round(float(np.median(values)), 3),
                median_change=round(float(np.median(values - reference)), 3),
            )
        )
    return rows


def analyze():
    records = read(REPORT / "geometry_pilot.csv")
    cities = sorted({r["city_id"] for r in records})
    if len(cities) != 24 or len(records) != 192 or any(r["status"] != "complete" for r in records):
        raise ValueError("Requires the complete two-load diagnostic")
    static = {
        r["city_id"]: float(r["road_d"]) * 100
        for r in read(REPORT / "geometry_cohort.csv")
        if r["city_id"] in cities
    }
    report = []
    for load in (250, 1000):
        configs = dict(
            base=(40, 4), reference30=(30, 4), reference50=(50, 4), budget3=(40, 3), budget5=(40, 5)
        )
        cells = {k: np.full((len(cities), 4), np.nan) for k in configs}
        for r in records:
            if int(r["requested"]) != load:
                continue
            city, w = r["city_id"], r["work"]
            path = ROOT / "layer_a_range" / city / f"{w}_{load}_{r['seed']}" / "requests.csv"
            trips = read(path)
            if len(trips) != load:
                raise ValueError("Incomplete request ledger")
            d = np.array([float(x["distance"]) for x in trips])
            t = np.array([float(x["elapsed"]) for x in trips])
            follow = np.array([(7200 - int(x["scheduled"])) / 60 for x in trips])
            censored = np.array([x["status"] in ("unfinished", "not_inserted") for x in trips])
            i, j = cities.index(city), list(BANDS).index(w)
            for k, (v, b) in configs.items():
                if (censored & (follow < b * 0.06 * d / v)).any():
                    raise ValueError("Follow-up too short for requested budget")
                cells[k][i, j] = utilities(d, t, v, b).mean()
            if not np.isclose(cells["base"][i, j], float(r["points"])):
                raise ValueError("Score mismatch")
        if not np.isfinite(cells["base"]).all():
            raise ValueError("Missing workload")
        cases = {k: x.mean(axis=1) for k, x in cells.items()}
        for a, b in combinations(range(4), 2):
            weights = np.full(4, 0.1)
            weights[[a, b]] = 0.4
            cases[f"{list(BANDS)[a]}+{list(BANDS)[b]}"] = cells["base"] @ weights
        cases["static_directness"] = np.array([static[c] for c in cities])
        for row in summarize(cities, cases):
            report.append(dict(load=load, **row))
    table(REPORT / "geometry_sensitivity.csv", report)


if __name__ == "__main__":
    analyze()
