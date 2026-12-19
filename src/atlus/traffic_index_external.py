"""Freeze and prospectively score the DDL candidate on unfamiliar Numbeo cities."""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .collect_roads import validate_city
from .data import city_identity, file_hash, write_json
from .graph_statistics import FEATURE_NAMES, cached_features
from .traffic_index_accuracy import (
    CONTEXT, TARGET, TREES, country_weights, estimator, graph_features, load_cohort, transform_panels,
)
from .traffic_index_ddl_speed import BASELINE, CORRECTION_CAP, FEATURES, coverage_crosswalk, load_ddl
from .traffic_index_mode_share import normalized

# Selection uses name, geography and inference-input support, independent of label value.
CASES = (
    ("Tijuana, Mexico", "Tijuana", "Mexico", "MEX", 507, -117.0372, 32.5364),
    ("Eskisehir, Turkey", "Eskisehir", "Turkey", "TUR", 4150, 30.5206, 39.7767),
    ("Mangalore, India", "Mangaluru", "India", "IND", 8934, 74.8425, 12.8717),
)
EDITION = "2026-mid"


def freeze(dataset, work):
    """This stage reads development data only. It has no external-label input."""
    prior = work / "experiments-0-1"
    ddl = work / "ddl-speed/run"
    source = json.loads((prior / "manifest.json").read_text())
    for path, expected in source["input_hashes"].items():
        if file_hash(dataset / path) != expected:
            raise ValueError(f"Frozen training input changed: {path}")
    record = json.loads((ddl / "manifest.json").read_text())
    for path, expected in record["prior_hashes"].items():
        if file_hash(prior / path) != expected:
            raise ValueError(f"Prior experiment changed: {path}")
    selected = pd.read_csv(ddl / "inner_selection.csv")
    if set(selected.selected_strength) != {1.}:
        raise ValueError("Expected the prior full-strength selected recipe")
    cohort = load_cohort(dataset)
    graph, _ = graph_features(dataset, cohort, work / "cache", workers=1)
    design = transform_panels(graph, cohort[list(CONTEXT)])["quantity"]
    weights = country_weights(cohort.country)
    medians = design.median()
    filled = design.fillna(medians)
    scaler = StandardScaler().fit(filled)
    model = estimator(TREES).fit(scaler.transform(filled), cohort[TARGET], sample_weight=weights)

    coverage = pd.read_csv(ddl / "coverage.csv", index_col="city_id").loc[cohort.index]
    available = coverage.index[coverage.status.eq("matched")]
    prior_predictions = pd.read_csv(prior / "experiment_1_predictions.csv", index_col="city_id").loc[cohort.index]
    if not prior_predictions[TARGET].equals(cohort[TARGET]):
        raise ValueError("Mismatch in frozen residual labels")
    residuals = cohort.loc[available, TARGET] - prior_predictions.loc[available, BASELINE]
    residual_weights = country_weights(cohort.loc[available, "country"])
    speed_scaler = StandardScaler().fit(coverage.loc[available, FEATURES], sample_weight=residual_weights)
    residual_model = Ridge(alpha=16, fit_intercept=False).fit(
        speed_scaler.transform(coverage.loc[available, FEATURES]), residuals, sample_weight=residual_weights,
    )
    frozen = work / "external-validation/frozen"
    frozen.mkdir(parents=True, exist_ok=False)
    artifact = frozen / "models.joblib"
    joblib.dump(dict(baseline=model, scaler=scaler, medians=medians, speed_scaler=speed_scaler,
                     residual_model=residual_model), artifact, compress=3)
    write_json(frozen / "manifest.json", {
        "artifact_sha256": file_hash(artifact), "training_cities": len(cohort),
        "correction_training_cities": len(available), "edition": EDITION,
        "strength": 1, "correction_cap": CORRECTION_CAP,
        "cases": [case[0] for case in CASES],
        "runner_sha256": file_hash(Path(__file__)),
        "previous_inputs": {
            "baseline_predictions": file_hash(prior / "experiment_1_predictions.csv"),
            "ddl_coverage": file_hash(ddl / "coverage.csv"),
        },
    })


def new_inputs(dataset, output, ddl_root):
    prior = pd.read_csv(dataset / "processed/city_manifest.csv")
    context = pd.read_csv(dataset / "processed/ghs_urban.csv").set_index("ghsl_urban_centre_id")
    world = pd.read_csv(dataset / "processed/worldcities.csv")
    original = pd.read_csv(dataset / "numbeo_traffic_index.csv")
    legacy = pd.read_csv(dataset / "raw/legacy_traffic_index.csv")
    prior_keys = {(normalized(label.split(",")[0]), normalized(label.split(",")[-1]))
                  for label in pd.concat([original.City, legacy.City])}
    matched_ghsl = set(prior.ghsl_urban_centre_id.dropna())
    domains = load_ddl(ddl_root)
    original_points = gpd.GeoDataFrame(
        prior, geometry=gpd.points_from_xy(prior.world_lon, prior.world_lat), crs=4326,
    )
    existing_ddl_ids = set(original_points.sjoin(domains[["id", "geometry"]], predicate="intersects").id)
    cases, features, rejected = {}, {}, []
    for label, city, country, iso3, ghs, lon, lat in CASES:
        key = (normalized(label.split(",")[0]), normalized(country))
        if key in prior_keys or ghs in matched_ghsl:
            raise ValueError(f"Previously exposed city or GHSL geography: {label}")
        world_row = world.loc[world.country_iso3.eq(iso3) & np.isclose(world.lng, lon)
                              & np.isclose(world.lat, lat)]
        if len(world_row) != 1 or not context.loc[ghs, "numeric_valid"]:
            raise ValueError(f"Could not confirm external context: {label}")
        context_name = normalized(context.loc[ghs, "urban_centre_name"])
        if context_name != normalized(city):
            raise ValueError(f"Unexpected GHSL identity for {label}: {context_name}")
        city_id = city_identity(label)
        path = output / "roads" / f"{city_id}.graphml"
        audit = validate_city(path, {
            "city_id": city_id, "longitude": lon, "latitude": lat, "country": country,
            "region": "", "match_status": "reviewed",
        }, {})
        if audit["status"] != "valid":
            rejected.append({"label": label, "reason": audit["reason"]})
            continue
        west, south, east, north = audit["bounds"]
        cases[city_id] = dict(label=label, city=city, country=country, country_iso3=iso3, world_lon=lon,
                              world_lat=lat, min_lon=west, min_lat=south, max_lon=east, max_lat=north,
                              ghsl_id=ghs, graph_sha256=audit["graph_sha256"],
                              **context.loc[ghs, list(CONTEXT)].to_dict())
        features[city_id], _ = cached_features(path, output / "graph_features", city_id, audit["graph_sha256"])
    if not features:
        raise ValueError("No eligible independent city has valid model inputs")
    places = pd.DataFrame.from_dict(cases, orient="index").rename_axis("city_id")
    graph = pd.DataFrame.from_dict(features, orient="index", columns=FEATURE_NAMES).astype(float)
    coverage = coverage_crosswalk(places, places, domains)
    if coverage.loc[coverage.status.eq("matched"), "ddl_id"].isin(existing_ddl_ids).any():
        raise ValueError("Candidate shares a DDL polygon with an original city")
    return places, graph, coverage, rejected


def score(dataset, work, ddl_root, inventory):
    """Construct and save predictions before joining independent labels."""
    output = work / "external-validation"
    frozen = output / "frozen"
    manifest = json.loads((frozen / "manifest.json").read_text())
    artifact = frozen / "models.joblib"
    if file_hash(artifact) != manifest["artifact_sha256"] or file_hash(Path(__file__)) != manifest["runner_sha256"]:
        raise ValueError("Frozen model or prediction code changed")
    models = joblib.load(artifact)
    places, graph, coverage, rejected = new_inputs(dataset, output, ddl_root)
    design = transform_panels(graph, places[list(CONTEXT)])["quantity"]
    baseline = models["baseline"].predict(models["scaler"].transform(design.fillna(models["medians"])))
    result = places[["label", "ghsl_id", "graph_sha256"]].join(coverage[["status", "ddl_id"]])
    result["baseline"] = baseline
    result["adjustment"] = 0.
    verified = coverage.status.eq("matched")
    if verified.any():
        ddl_inputs = models["speed_scaler"].transform(coverage.loc[verified, FEATURES])
        result.loc[verified, "adjustment"] = np.clip(models["residual_model"].predict(ddl_inputs),
                                                    0, manifest["correction_cap"])
    result["ddl_corrected"] = result.baseline + manifest["strength"] * result.adjustment
    prediction_path = output / "frozen_predictions.csv"
    with prediction_path.open("x", encoding="utf-8", newline="") as file:
        result.to_csv(file)

    labels = pd.read_csv(inventory)
    eligible = labels.loc[labels.edition.eq(EDITION) & labels.new_name]
    comparison = result.reset_index().merge(eligible[["label", TARGET]], on="label", validate="one_to_one")
    if len(comparison) != len(result):
        raise ValueError("Missing independent labels for otherwise eligible predictions")
    summary = comparison[["label", TARGET, "baseline", "ddl_corrected"]].copy()
    for name in ("baseline", "ddl_corrected"):
        summary[f"{name}_absolute_error"] = (summary[name] - summary[TARGET]).abs()
    summary.to_csv(output / "independent_scores.csv", index=False)
    write_json(output / "score_manifest.json", {
        "predictions_sha256": file_hash(prediction_path),
        "label_inventory_sha256": file_hash(inventory),
        "fixed_edition": EDITION, "scored_cities": len(summary),
        "scored_high_index_cities": int(summary[TARGET].ge(240).sum()), "graph_exclusions": rejected,
    })
    print(summary.to_string(index=False))
    print(summary[["baseline_absolute_error", "ddl_corrected_absolute_error"]].mean().to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--work", type=Path, default=Path("dataset/outputs/traffic-index-accuracy"))
    parser.add_argument("--ddl", type=Path, default=Path("dataset/outputs/mobility-data-pilot"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "freeze":
            freeze(args.dataset, args.work)
        else:
            score(args.dataset, args.work, args.ddl, args.work / "external-validation/source/label_inventory.csv")


if __name__ == "__main__":
    main()
