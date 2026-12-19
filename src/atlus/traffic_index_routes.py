"""Compare uniform and population-weighted routes on the frozen Atlus benchmark."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import floor
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.windows import Window, from_bounds
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from shapely.geometry import box
from shapely.ops import unary_union
from threadpoolctl import threadpool_limits

from .data import file_hash, write_json
from .graph_cleaning import clean_graph, load_graph
from .graph_statistics import routing_graph
from .traffic_index_accuracy import (
    COMPONENTS, CONTEXT, TARGET, TREES, country_weights, estimator, graph_features,
    load_cohort, metric_table, paired_report, preprocess, transform_panels, validate_folds, weighted_quantile,
)

CELL_METRES = 1000
SNAP_LIMIT = 2000
TILE_PREFIX = "GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0_"
COLUMNS = ("log_route_p90_km", "mean_detour_ratio", "unreachable_share")
TIME = COMPONENTS[0]


def tile_ids(bounds):
    west, south, east, north = bounds
    first_row = floor((89.0995835 - north) / 10) + 1
    last_row = floor((89.0995835 - south) / 10) + 1
    first_col = floor((west + 180.007916) / 10) + 1
    last_col = floor((east + 180.007916) / 10) + 1
    return [f"R{row}_C{col}" for row, col in product(range(first_row, last_row + 1),
                                                    range(first_col, last_col + 1))]


def tile_path(roots, tile):
    names = (f"{TILE_PREFIX}{tile}.zip", f"{TILE_PREFIX}{tile}.zip".lower())
    for root, name in product(roots, names):
        path = root / name
        if path.is_file() and path.stat().st_size:
            return path.resolve()
    raise ValueError(f"Missing GHSL population tile {tile}")


def city_population(bounds, tiles, project):
    footprint = box(*bounds)
    pieces, records = [], []
    observed, total = 0, 0
    for tile in tiles:
        with ZipFile(tile) as archive:
            layer, = [name for name in archive.namelist() if name.lower().endswith(".tif")]
        with rasterio.open(f"zip://{tile.as_posix()}!{layer}") as raster:
            if raster.crs.to_epsg() != 4326 or not np.allclose(raster.res, 1 / 120, atol=1e-7):
                raise ValueError(f"Unexpected GHSL grid: {tile}")
            overlap = footprint.intersection(box(*raster.bounds))
            if overlap.area == 0:
                continue
            pieces.append(overlap)
            window = from_bounds(*overlap.bounds, transform=raster.transform)
            row0, col0 = max(0, floor(window.row_off)), max(0, floor(window.col_off))
            row1 = min(raster.height, int(np.ceil(window.row_off + window.height)))
            col1 = min(raster.width, int(np.ceil(window.col_off + window.width)))
            clip = Window(col0, row0, col1 - col0, row1 - row0)
            mass = raster.read(1, window=clip, masked=True).astype(float).filled(-1)
            transform = raster.window_transform(clip)
            row, col = np.indices(mass.shape)
            lon, lat = transform * (col + .5, row + .5)
            west, south, east, north = bounds
            inside = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
            valid = inside & np.isfinite(mass) & (mass >= 0)
            observed += int(valid.sum())
            total += int(inside.sum())
            inhabited = valid & (mass > 0)
            x, y = project.transform(lon[inhabited], lat[inhabited])
            records.append(np.column_stack((np.floor(x / CELL_METRES), np.floor(y / CELL_METRES),
                                            mass[inhabited])))
    if footprint.difference(unary_union(pieces)).area > 1e-6 * footprint.area:
        raise ValueError("Population tiles do not cover the full graph bounds")
    if total == 0 or observed == 0:
        raise ValueError("No valid GHSL data inside the graph bounds")
    pixels = pd.DataFrame(np.concatenate(records), columns=["x", "y", "population"])
    cells = pixels.groupby(["x", "y"]).population.sum()
    if len(cells) < 2:
        raise ValueError("At least two inhabited grid cells are required")
    xy = (cells.index.to_frame(index=False).to_numpy() + .5) * CELL_METRES
    return xy, cells.to_numpy(), observed / total


def route_length_matrix(directed, project, xy):
    graph = routing_graph(directed)
    nodes = list(graph)
    x, y = project.transform([directed.nodes[n]["x"] for n in nodes],
                             [directed.nodes[n]["y"] for n in nodes])
    snap_distance, snapped = cKDTree(np.column_stack((x, y))).query(xy)
    connected = snap_distance <= SNAP_LIMIT
    unique, reverse = np.unique(snapped, return_inverse=True)
    network = nx.to_scipy_sparse_array(graph, nodelist=nodes, weight="length", format="csr")
    network.indices = network.indices.astype(np.int32, copy=False)
    network.indptr = network.indptr.astype(np.int32, copy=False)
    lengths = dijkstra(network, directed=True, indices=unique)[:, unique][np.ix_(reverse, reverse)]
    lengths += snap_distance[:, None] + snap_distance[None, :]
    lengths[~(connected[:, None] & connected[None, :])] = np.inf
    return lengths, connected


def route_summaries(xy, population, lengths):
    straight = cdist(xy, xy)
    pairs = straight > 0
    scale = np.median(straight[pairs])
    direct, route = straight[pairs], lengths[pairs]
    reachable = np.isfinite(route)
    if not reachable.any():
        raise ValueError("No reachable pairs to summarize")
    decay = np.exp(-direct / scale)
    mass = population / population.sum()
    weights = {"uniform": decay, "population": decay * np.outer(mass, mass)[pairs]}
    results = {}
    for mode, weight in weights.items():
        finite = weight[reachable]
        results[mode] = dict(zip(COLUMNS, (
            np.log1p(weighted_quantile(route[reachable] / 1000, finite, .90)),
            np.average(route[reachable] / direct[reachable], weights=finite),
            weight[~reachable].sum() / weight.sum(),
        )))
    return results


def city_features(path, expected, bounds, tiles):
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected:
        contents = contents.replace(b"\r\n", b"\n")
    if sha256(contents).hexdigest() != expected:
        raise ValueError(f"Graph bytes do not match the frozen manifest: {path}")
    directed, _, audit, _, _ = clean_graph(load_graph(BytesIO(contents)))
    project = Transformer.from_crs(4326, audit["area_crs"], always_xy=True)
    xy, population, coverage = city_population(bounds, tiles, project)
    lengths, connected = route_length_matrix(directed, project, xy)
    routes = route_summaries(xy, population, lengths)
    quality = {
        "native_raster_valid_fraction": coverage, "inhabited_cells": len(xy),
        "population_in_bounds": population.sum(), "snap_cell_share": connected.mean(),
        "snap_population_share": population[connected].sum() / population.sum(),
    }
    return routes, quality


def leaf_time_prediction(model, fit, test, commute, weights):
    """Reuse the fitted traffic-index leaves to localize the commute-time error."""
    leaves, held = model.apply(fit), model.apply(test)
    result = np.zeros(len(test))
    weighted = commute * weights
    for column, tree in enumerate(model.estimators_):
        assignments, queries = leaves[:, column], held[:, column]
        count = tree.tree_.node_count
        sums = np.bincount(assignments, weights=weighted, minlength=count)
        mass = np.bincount(assignments, weights=weights, minlength=count)
        result += sums[queries] / mass[queries]
    return result / len(model.estimators_)


def run_models(cohort, outer, designs, prior):
    predictions = []
    for fold in range(5):
        train, test = outer.index[outer.ne(fold)], outer.index[outer.eq(fold)]
        training = cohort.loc[train]
        w = country_weights(training.country)
        result = pd.DataFrame(index=test).assign(fold=fold)
        for mode, design in designs.items():
            fit, held = preprocess(design, train, test)
            model = estimator(TREES).fit(fit, training[TARGET], sample_weight=w)
            result[mode] = model.predict(held)
            result[f"commute_{mode}"] = leaf_time_prediction(model, fit, held, training[TIME].to_numpy(), w)
        np.testing.assert_allclose(result.baseline, prior.loc[test, "quantity_extra_trees"], rtol=0, atol=1e-10)
        predictions.append(result)
        print(f"Completed held-out country fold {fold + 1}/5", flush=True)
    return pd.concat(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("dataset/outputs/traffic-index-accuracy")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--tiles", type=Path, nargs="+", required=True)
    parser.add_argument("--prior-run", type=Path, default=root / "experiments-0-1")
    parser.add_argument("--graph-cache", type=Path, default=root / "cache")
    parser.add_argument("--output", type=Path, default=root / "population-routes")
    args = parser.parse_args()
    manifest = json.loads((args.prior_run / "manifest.json").read_text())
    for path, expected in manifest["input_hashes"].items():
        if file_hash(args.dataset / path) != expected:
            raise ValueError(f"Frozen dataset input has changed: {path}")
    cohort = load_cohort(args.dataset)
    folds = pd.read_csv(args.prior_run / "outer_folds.csv", index_col="city_id")
    outer = folds.loc[cohort.index, "country_fold"]
    validate_folds(cohort, outer, 5, country_disjoint=True)
    prior = pd.read_csv(args.prior_run / "experiment_1_predictions.csv", index_col="city_id")
    if not prior.index.is_unique or not prior.loc[cohort.index, "fold"].equals(outer):
        raise ValueError("Experiment 1 predictions do not match the frozen country folds")

    fields = ["min_lon", "min_lat", "max_lon", "max_lat"]
    bounds = pd.read_csv(args.dataset / "processed/city_manifest.csv", index_col="city_id").loc[cohort.index, fields]
    plan = {city: [tile_path(args.tiles, tile) for tile in tile_ids(coords)]
            for city, coords in bounds.iterrows()}
    print(f"Found {len(set(path for paths in plan.values() for path in paths))} tiles for all {len(plan)} cities",
          flush=True)
    records, audits = {"uniform": {}, "population": {}}, {}
    for number, (city, rows) in enumerate(cohort.iterrows(), 1):
        try:
            features, quality = city_features(args.dataset / rows.graph_path, rows.graph_sha256,
                                              bounds.loc[city].to_numpy(), plan[city])
        except (OSError, ValueError) as exc:
            raise ValueError(f"Population route extraction failed for {city}: {exc}") from exc
        for mode in records:
            records[mode][city] = features[mode]
        audits[city] = quality
        if number % 20 == 0 or number == len(cohort):
            print(f"Computed both route panels for {number}/{len(cohort)} cities", flush=True)
    route_data = {mode: pd.DataFrame.from_dict(rows, orient="index") for mode, rows in records.items()}
    graph, _ = graph_features(args.dataset, cohort, args.graph_cache, workers=1)
    baseline = transform_panels(graph, cohort[list(CONTEXT)])["quantity"]
    designs = {"baseline": baseline, **{mode: baseline.join(frame) for mode, frame in route_data.items()}}
    with threadpool_limits(limits=1):
        predictions = run_models(cohort, outer, designs, prior)
    if not predictions.index.is_unique or set(predictions.index) != set(cohort.index):
        raise ValueError("Expected one prediction per city in the frozen cohort")
    args.output.mkdir(parents=True, exist_ok=False)
    quality = pd.DataFrame.from_dict(audits, orient="index").rename_axis("city_id")
    quality.to_csv(args.output / "coverage.csv")
    pd.concat(route_data, axis=1).rename_axis("city_id").to_csv(args.output / "route_features.csv")
    predictions.join(cohort[["city", "country", TARGET, TIME]]).to_csv(args.output / "predictions.csv")
    metrics = metric_table(predictions, cohort, list(designs))
    metrics.to_csv(args.output / "metrics.csv", index=False)
    high = cohort.loc[predictions.index, TARGET].ge(240)
    comparisons = [("baseline", "uniform"), ("baseline", "population"), ("uniform", "population")]
    paired = pd.concat([
        paired_report(rows, cohort, comparisons)[1].assign(scope=scope, cities=len(rows))
        for scope, rows in (("overall", predictions), ("high_index", predictions.loc[high]))
    ], ignore_index=True)
    paired.to_csv(args.output / "paired.csv", index=False)
    write_json(args.output / "manifest.json", {
        "runner_sha256": file_hash(Path(__file__)),
        "prior_manifest_sha256": file_hash(args.prior_run / "manifest.json"),
        "fold_sha256": file_hash(args.prior_run / "outer_folds.csv"),
        "model": "fixed ExtraTrees C+Q with three added route features per treatment",
        "population_source": "GHS-POP R2023A epoch 2020 EPSG:4326 30 arc-second V1.0",
        "grid_m": CELL_METRES, "snap_limit_m": SNAP_LIMIT, "rasterio": rasterio.__version__,
        "tiles": {path.name: file_hash(path) for path in sorted({p for values in plan.values() for p in values})},
        "city_tiles": {city: [path.name for path in values] for city, values in plan.items()},
    })
    print(metrics.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
