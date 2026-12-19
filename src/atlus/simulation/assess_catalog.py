"""Coverage, conservation checks and external association screens for the entire cohort."""

import argparse
from collections import Counter, defaultdict
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from atlus.data import file_hash, write_json
from .mobility import PILOT, catalog, observed, table, bounds, tiles, locate, KINDS, address


def rank(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def check_artifact(path, coverage):
    if file_hash(path) != coverage["artifact_sha256"]:
        raise ValueError("Demand file changed")
    with np.load(path) as data:
        q = data["probabilities"]
        if (
            not np.isfinite(q).all()
            or np.any(q < 0)
            or not np.isclose(q.sum(), 1)
            or np.any(q[data["origins"][:, None] == data["destinations"][None, :]] != 0)
        ):
            raise ValueError("Invalid OD probabilities")
        flow = data["trip_fraction"]
        edges = data["directed_edges"]
        if (
            not np.isclose(flow @ data["lengths_m"] / 1000, coverage["mean_km"])
            or not np.isfinite(flow).all()
            or flow.min() < 0
            or flow.max() > 1.00000001
        ):
            raise ValueError("Invalid assignment")
        # At every node, departures minus arrivals equal outgoing minus incoming load.
        balance = np.zeros(len(data["nodes"]))
        balance[data["origins"]] += q.sum(axis=1)
        balance[data["destinations"]] -= q.sum(axis=0)
        np.add.at(balance, edges[:, 0], -flow)
        np.add.at(balance, edges[:, 1], flow)
        if np.max(np.abs(balance)) > 1e-8:
            raise ValueError("Node balance failed")


def station_screen(candidates, radius):
    """One nearest match per station and per city segment. Compare ranks within city."""
    chosen, seen = defaultdict(list), set()
    for r in sorted(candidates, key=lambda x: (x["distance_m"], x["station"], x["city_id"])):
        edge = (r["city_id"], r["u"], r["v"])
        if r["distance_m"] <= radius and r["station"] not in seen and edge not in seen:
            seen.update((edge, r["station"]))
            chosen[r["city_id"]].append(r)
    results = []
    for city, group in chosen.items():
        if len(group) < 3:
            continue
        both = {
            key: rank([r[key] for r in group], [r["observed_daily"] for r in group])
            for key in ("modeled", "uniform")
        }

        # Compare shares of the same selected counters. Scale-free and bounded.
        def shares(key):
            values = np.array([r[key] for r in group], dtype=float)
            return values / values.sum() if values.sum() else None

        measured = shares("observed_daily")
        for key in ("modeled", "uniform"):
            prediction = shares(key)
            both[key + "_tv"] = (
                None if prediction is None else float(abs(prediction - measured).sum() / 2)
            )
        both["equal_tv"] = float(abs(1 / len(group) - measured).sum() / 2)
        results.append(dict(city_id=city, radius_m=radius, stations=len(group), **both))
    return results


def pressure(rows):
    """Demand proxies are not simulated speeds or count estimates."""
    return {
        key: rank([r[key] for r in rows], [r["center_congestion"] for r in rows])
        for key in ("residents_per_road_km", "weighted_pressure", "uniform_pressure")
    }


def report(out):
    rows = catalog()
    external = observed(rows)
    coverage, counters, missing = [], [], []
    source_tiles = set()
    for row in rows:
        city = row["city_id"]
        folder = out / city
        if not (folder / "complete.json").exists():
            missing.append(city)
            continue
        result = json.loads((folder / "complete.json").read_text())
        r = result["coverage"]
        if city != r["city_id"] or r["graph_sha256"] != row["graph_sha256"]:
            raise ValueError("Stale graph metadata")
        check_artifact(folder / "demand.npz", r)
        source_tiles.update((k, t) for k in KINDS for t in tiles(bounds(row)))
        for point in result["stations"]:
            counters.append(dict(city_id=city, **point))
        r["residents_per_road_km"] = r["pop_in_bounds"] * r["population_share"] / r["road_km"]
        r["weighted_pressure"] = r["residents_per_road_km"] * r["mean_km"]
        r["uniform_pressure"] = r["residents_per_road_km"] * r["uniform_mean_km"]
        r["station_candidates"] = len(result["stations"])
        r["sumo_field_validated"] = False
        r.update(
            tomtom_key="",
            center_speed=None,
            center_congestion=None,
            metro_speed=None,
            metro_congestion=None,
        )
        r.update(external.get(city, {}))
        coverage.append(r)
    if missing:
        raise ValueError(f"Incomplete catalog: {len(missing)} missing, including {missing[:8]}")
    table(out / "coverage.csv", coverage)
    features = []
    for row, r in zip(rows, coverage, strict=True):
        w, s, e, n = bounds(row)
        features.append(
            dict(
                type="Feature",
                properties=r,
                geometry=dict(
                    type="Polygon", coordinates=[[[w, s], [e, s], [e, n], [w, n], [w, s]]]
                ),
            )
        )
    write_json(out / "footprints.geojson", dict(type="FeatureCollection", features=features))
    table(out / "station_candidates.csv", counters)
    checks = []
    for radius in (50, 75, 100):
        checks.extend(station_screen(counters, radius))
    table(out / "station_checks.csv", checks)
    matches = [r for r in coverage if r["tomtom_key"]]
    primary = [r for r in matches if r["destination_basis"] == "nonresidential"]
    group = defaultdict(list)
    for r in primary:
        group[r["country"]].append(r)
    countries = [
        dict(country=c, cities=len(rr), **pressure(rr))
        for c, rr in sorted(group.items())
        if len(rr) >= 5
    ]
    table(out / "countries.csv", countries)
    unique = Counter(r["split_group"] for r in primary)
    summary = dict(
        cities=len(rows),
        countries=len({r["country"] for r in coverage}),
        destinations=dict(Counter(r["destination_basis"] for r in coverage)),
        matched=len(matches),
        matched_nonres=len(primary),
        all_matched=pressure(matches),
        primary=pressure(primary),
        single_metro=pressure([r for r in primary if unique[r["split_group"]] == 1]),
        covered_80pct=pressure(
            [r for r in primary if min(r["population_share"], r["attraction_share"]) >= 0.8]
        ),
        station_cities=len({r["city_id"] for r in counters}),
        station_candidates=len(counters),
        pairs=sum(r["pairs"] for r in coverage),
    )
    print(json.dumps(summary, indent=2), flush=True)
    table(
        out / "tiles.csv",
        [
            dict(kind=k, tile=t, url=address(k, t), sha256=file_hash(locate(k, t)))
            for k, t in sorted(source_tiles)
        ],
    )
    files = [
        PILOT / "ranking",
        PILOT / "measured_traffic/stations.csv",
        Path("dataset/traffic_index.csv"),
        Path("dataset/processed/city_manifest.csv"),
        Path(__file__),
        Path(__file__).with_name("mobility.py"),
        Path(__file__).with_name("tiles.py"),
    ]
    write_json(
        out / "assessment.json",
        dict(
            summary=summary,
            python=platform.python_version(),
            versions={
                p: version(p)
                for p in ["scipy", "numpy", "rasterio", "networkx", "shapely", "pyproj"]
            },
            hashes={str(p): file_hash(p) for p in files + list(out.glob("*.csv"))},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)
