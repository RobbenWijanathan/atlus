"""Verified 2019 Akbar/DDL speed correction on frozen Numbeo country folds."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import file_hash, write_json
from .traffic_index_accuracy import (
    CONTEXT, TARGET, TREES, country_folds, country_weights, estimator, graph_features,
    load_cohort, metric_table, paired_report, preprocess, transform_panels, validate_folds,
)
from .traffic_index_mode_share import normalized

FEATURES = ["uncongested_speed_index", "congestion_index"]
CUTOFF = 240
STRENGTHS = (0., .25, .5, 1.)
CORRECTION_CAP = 40
DIAGNOSTIC_STRENGTH = .5
BASELINE = "quantity_extra_trees"
RELEASE_HASHES = {
    "congestion_zip": "ad36b97cf9b6bcfaabc23fa06766f0e8b8e76584ae02bb5934a6f56baf17c31a",
    "bounds_zip": "66950266b74316f1f1d3d57947f4861aca6e2a4f035357dd8f19dd56b129e3c2",
}
ALIASES = {
    "antwerp__belgium": "Antwerpen",
    "bangalore__india": "Bengaluru",
    "cebu__philippines": "Cebu City",
    "cologne__germany": "Köln",
    "davao__philippines": "Davao City",
    "delhi__india": "New Delhi",
    "minneapolis__mn__united_states": "Minneapolis [Saint Paul]",
    "munich__germany": "München",
    "naples__italy": "Napoli",
    "prague__czech_republic": "Praha",
    "quebec_city__canada": "Québec",
    "rome__italy": "Roma",
    "warsaw__poland": "Warszawa",
}
LA = "los_angeles__ca__united_states"


def load_ddl(root):
    for name, expected in RELEASE_HASHES.items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Unexpected bytes in pinned DDL release file {name}")
    with ZipFile(root / "bounds_zip") as archive:
        canonical = archive.read("ddl-urban-boundaries-global-v0.3.0.gpkg")
        if file_hash(root / "boundaries.gpkg") != sha256(canonical).hexdigest():
            raise ValueError("Extracted boundary file does not match the pinned archive")
    boundaries = gpd.read_file(root / "boundaries.gpkg", columns=["id", "name", "alpha3"])
    with ZipFile(root / "congestion_zip") as archive:
        indices = pd.read_parquet(BytesIO(archive.read("ddl-congestion.parquet")))
    if not indices.traffic_year.eq(2019).all() or not np.isfinite(indices[FEATURES]).all().all():
        raise ValueError("Invalid year or incomplete Akbar speed indices")
    return boundaries.merge(indices[["id", "traffic_year", *FEATURES]], on="id", how="left", validate="one_to_one")


def coverage_crosswalk(cohort, geography, boundaries):
    points = geography.loc[cohort.index].copy()
    points["point_source"] = "Atlus reference"
    if LA in points.index:
        points.loc[LA, ["world_lon", "world_lat", "point_source"]] = [
            -118.242921, 34.053762, "Verified Los Angeles City Hall point",
        ]
    points = gpd.GeoDataFrame(points, geometry=gpd.points_from_xy(points.world_lon, points.world_lat),
                              crs="EPSG:4326")
    joined = points.sjoin(boundaries, how="left", predicate="intersects")
    projected = boundaries.set_index("id").to_crs(6933)
    results = []
    for city_id, group in joined.groupby(level=0, sort=False):
        row = group.iloc[0]
        in_country = group.loc[group.alpha3.eq(row.country_iso3)]
        entry = {"city_id": city_id, "point_source": row.point_source,
                 "candidate_names": " | ".join(in_country.name.astype(str)),
                 "candidate_ids": " | ".join(in_country.id.astype(str)),
                 "status": "no_same_country_boundary"}
        if len(in_country) > 1:
            entry["status"] = "multiple_same_country_boundaries"
        if len(in_country) == 1:
            hit = in_country.iloc[0]
            expected = ALIASES.get(city_id, cohort.loc[city_id, "city"])
            if normalized(hit["name"]) != normalized(expected):
                entry["status"] = "different_agglomeration_name"
            elif pd.isna(hit.traffic_year):
                entry["status"] = "no_published_speed_pair"
            else:
                entry["status"] = "matched"
                geom = projected.loc[hit.id, "geometry"]
                envelope = gpd.GeoSeries([box(row.min_lon, row.min_lat, row.max_lon, row.max_lat)],
                                         crs=4326).to_crs(6933).iloc[0]
                entry.update(ddl_id=hit.id, ddl_name=hit["name"], traffic_year=int(hit.traffic_year),
                             ddl_area_in_road_envelope=geom.intersection(envelope).area / geom.area,
                             **{feature: hit[feature] for feature in FEATURES})
        results.append(entry)
    coverage = pd.DataFrame(results).set_index("city_id").reindex(cohort.index)
    matched = coverage.status.eq("matched")
    duplicates = coverage.loc[matched, "ddl_id"].duplicated(keep=False)
    coverage.loc[duplicates.index[duplicates], "status"] = "shared_verified_agglomeration"
    return coverage


def baseline_forecast(panel, cohort, train, test):
    fit, held = preprocess(panel, train, test)
    training = cohort.loc[train]
    return pd.Series(estimator(TREES).fit(
        fit, training[TARGET], sample_weight=country_weights(training.country),
    ).predict(held), index=test)


def correction(residual, cohort, coverage, test):
    """Fit a centered, positive-only residual correction where both indices exist."""
    train = residual.index[coverage.loc[residual.index, "status"].eq("matched")]
    eligible = test[coverage.loc[test, "status"].eq("matched")]
    result = pd.Series(0., index=test)
    if not len(eligible) or len(train) < 3:
        return result
    weights = country_weights(cohort.loc[train, "country"])
    scaler = StandardScaler().fit(coverage.loc[train, FEATURES], sample_weight=weights)
    model = Ridge(alpha=16, fit_intercept=False).fit(
        scaler.transform(coverage.loc[train, FEATURES]), residual.loc[train], sample_weight=weights,
    )
    result.loc[eligible] = np.clip(model.predict(scaler.transform(coverage.loc[eligible, FEATURES])),
                                   0, CORRECTION_CAP)
    return result


def select_strength(target, country, baseline, adjustment):
    """Select the smallest tied dose minimizing high-index MAE with no aggregate loss."""
    errors = pd.DataFrame({strength: (target - baseline - strength * adjustment).abs()
                           for strength in STRENGTHS})
    scores = pd.DataFrame({
        "country_mae": errors.groupby(country).mean().mean(),
        "city_mae": errors.mean(),
        "high_mae": errors.loc[target.ge(CUTOFF)].mean(),
    })
    scores["eligible"] = (scores.country_mae.le(scores.loc[0., "country_mae"] + 1e-10)
                          & scores.city_mae.le(scores.loc[0., "city_mae"] + 1e-10))
    selected = scores.loc[scores.eligible].sort_values("high_mae", kind="stable").index[0]
    return float(selected), scores.rename_axis("strength")


def validation_folds(cohort, outer_number, training, inner_map):
    saved = inner_map.loc[inner_map.outer_fold.eq(outer_number), "inner_fold"]
    if not saved.index.is_unique or set(saved.index) != set(training):
        raise ValueError("Invalid frozen inner folds")
    finished = saved.reindex(training)
    validate_folds(cohort.loc[training], finished, 4, country_disjoint=True)
    return finished


def fit_outer(panel, cohort, coverage, inner):
    inner_base, inner_delta = [], []
    for fold in range(4):
        train, held = inner.index[inner.ne(fold)], inner.index[inner.eq(fold)]
        inner_base.append(baseline_forecast(panel, cohort, train, held))
        # Training a correction for this validation fold requires residuals
        # computed without using any labels from that validation fold.
        sub = country_folds(cohort.loc[train, "country"], 3)
        validate_folds(cohort.loc[train], sub, 3, country_disjoint=True)
        training_predictions = pd.concat([
            baseline_forecast(panel, cohort, sub.index[sub.ne(s)], sub.index[sub.eq(s)])
            for s in range(3)
        ])
        errors = cohort.loc[train, TARGET] - training_predictions.reindex(train)
        inner_delta.append(correction(errors, cohort, coverage, held))
    return pd.concat(inner_base).reindex(inner.index), pd.concat(inner_delta).reindex(inner.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    work = Path("dataset/outputs/traffic-index-accuracy")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--ddl", type=Path, default=Path("dataset/outputs/mobility-data-pilot"))
    parser.add_argument("--prior-run", type=Path, default=work / "experiments-0-1")
    parser.add_argument("--cache", type=Path, default=work / "cache")
    parser.add_argument("--output", type=Path, default=work / "ddl-speed/run")
    parser.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    previous = json.loads((args.prior_run / "manifest.json").read_text())
    for name, checksum in previous["input_hashes"].items():
        if file_hash(args.dataset / name) != checksum:
            raise ValueError(f"Frozen input changed: {name}")
    cohort = load_cohort(args.dataset)
    places = pd.read_csv(args.dataset / "processed/worldcities.csv", usecols=["worldcity_id", "country_iso3"])
    cities = pd.read_csv(args.dataset / "processed/city_manifest.csv").merge(
        places, on="worldcity_id", how="left", validate="many_to_one",
    ).set_index("city_id")
    coverage = coverage_crosswalk(cohort, cities, load_ddl(args.ddl))
    eligible = coverage.status.eq("matched")
    high = cohort[TARGET].ge(CUTOFF)
    cols = [TARGET, "city", "country"]
    print(f"Coverage: {eligible.sum()}/{len(cohort)} cities, "
          f"{cohort.loc[eligible, 'country'].nunique()} countries, {(high & eligible).sum()}/{high.sum()} high-index",
          flush=True)
    print(coverage.join(cohort[cols]).loc[high, ["city", "status", "candidate_names"]].to_string(), flush=True)
    if args.coverage_only:
        args.output.mkdir(parents=True, exist_ok=False)
        coverage.join(cohort[cols]).to_csv(args.output / "coverage.csv")
        return
    if (high & eligible).sum() <= high.sum() / 2:
        raise ValueError("Fewer than a majority of high-index cities have verified speed inputs")

    outer = pd.read_csv(args.prior_run / "outer_folds.csv", index_col="city_id").loc[cohort.index, "country_fold"]
    validate_folds(cohort, outer, 5, country_disjoint=True)
    prior = pd.read_csv(args.prior_run / "experiment_1_predictions.csv", index_col="city_id").loc[cohort.index]
    if not prior.index.is_unique or not prior.fold.equals(outer) or not prior[TARGET].equals(cohort[TARGET]):
        raise ValueError("Frozen labels or outer predictions differ")
    inner_map = pd.read_csv(args.prior_run / "inner_folds.csv", index_col="city_id")
    graph, _ = graph_features(args.dataset, cohort, args.cache, workers=1)
    panel = transform_panels(graph, cohort[list(CONTEXT)])["quantity"]

    forecasts, inner_scores = [], []
    with threadpool_limits(limits=1):
        for fold in range(5):
            train, test = outer.index[outer.ne(fold)], outer.index[outer.eq(fold)]
            inner = validation_folds(cohort, fold, train, inner_map)
            inner_base, inner_delta = fit_outer(panel, cohort, coverage, inner)
            chosen, scores = select_strength(cohort.loc[train, TARGET], cohort.loc[train, "country"],
                                             inner_base, inner_delta)
            inner_scores.append(scores.reset_index().assign(fold=fold, selected_strength=chosen))
            base = baseline_forecast(panel, cohort, train, test)
            np.testing.assert_allclose(base, prior.loc[test, BASELINE], rtol=0, atol=1e-10)
            adjustment = correction(cohort.loc[train, TARGET] - inner_base, cohort, coverage, test)
            forecasts.append(pd.DataFrame({
                "baseline": base, "ddl_selected": base + chosen * adjustment,
                "ddl_half_strength": base + DIAGNOSTIC_STRENGTH * adjustment,
                "raw_correction": adjustment, "fold": fold, "strength": chosen,
            }))
            print(f"Completed outer fold {fold + 1}/5, selected strength {chosen:g}", flush=True)
    forecasts = pd.concat(forecasts)
    if not forecasts.index.is_unique or set(forecasts.index) != set(cohort.index):
        raise ValueError("Incomplete held-out predictions")

    args.output.mkdir(parents=True, exist_ok=False)
    coverage.join(cohort[cols]).to_csv(args.output / "coverage.csv")
    forecasts.join(cohort[cols]).join(coverage[["status", "ddl_id"]]).to_csv(args.output / "predictions.csv")
    pd.concat(inner_scores).to_csv(args.output / "inner_selection.csv", index=False)
    models = ["baseline", "ddl_selected", "ddl_half_strength"]
    metrics = metric_table(forecasts, cohort, models)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    pairs = [("baseline", name) for name in models[1:]]
    paired = pd.concat([
        paired_report(forecasts.loc[mask.reindex(forecasts.index)], cohort, pairs)[1].assign(scope=scope)
        for scope, mask in (("overall", high.notna()), ("high_index", high),
                            ("high_index_verified", high & eligible))
    ], ignore_index=True)
    paired.to_csv(args.output / "paired.csv", index=False)
    write_json(args.output / "manifest.json", {
        "runner_hash": file_hash(Path(__file__)), "ddl_release_hashes": RELEASE_HASHES,
        "worldcities_hash": file_hash(args.dataset / "processed/worldcities.csv"),
        "prior_hashes": {name: file_hash(args.prior_run / name) for name in (
            "manifest.json", "experiment_1_predictions.csv", "outer_folds.csv", "inner_folds.csv",
        )},
        "features": FEATURES, "ridge_alpha": 16, "correction_cap": CORRECTION_CAP,
        "strength_grid": STRENGTHS, "diagnostic_strength": DIAGNOSTIC_STRENGTH,
    })
    print(metrics.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
