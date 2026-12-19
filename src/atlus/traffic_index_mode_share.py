"""Audit independent mode shares and evaluate the augmented model on frozen country folds."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from pyproj import Geod
from threadpoolctl import threadpool_limits

from .data import file_hash, write_json
from .traffic_index_accuracy import (
    CONTEXT, TARGET, TREES, country_weights, estimator, graph_features, load_cohort, metric_table,
    paired_report, preprocess, transform_panels, validate_folds,
)

YEAR_MIN = 2010
YEAR_MAX = 2024
DISTANCE_KM = 35
BASELINE = "quantity_extra_trees"
SHARES = ["Car", "Bus", "Active"]
MODEL_FEATURES = ["private_motorized_share", "public_transport_share"]
COUNTRY_NAMES = {"czechrepublic": "czechia", "turkey": "turkiye", "taiwanchina": "taiwan",
                 "hongkongchina": "hongkong"}


def normalized(value):
    ascii_name = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", ascii_name.lower())


def audited_crosswalk(cohort, coordinates, source):
    """Select latest eligible observation for one unambiguous same-country city."""
    source = source.copy()
    source["country_key"] = source.Country.map(normalized)
    source["city_key"] = source.City.map(normalized)
    source["year"] = pd.to_numeric(source.year, errors="coerce")
    for name in ["latitude", "longitude", *SHARES]:
        source[name] = pd.to_numeric(source[name], errors="coerce")
    rows = []
    geod = Geod(ellps="WGS84")
    for city_id, city in cohort.iterrows():
        key = normalized(city.country)
        key = COUNTRY_NAMES.get(key, key)
        same = source.loc[source.country_key.eq(key) & source.city_key.eq(normalized(city.city))].copy()
        location = coordinates.loc[city_id]
        entry = {"city_id": city_id, "city": city.city, "country": city.country,
                 "name_matches": len(same), "nearby_name_matches": 0, "dated_matches": 0,
                 "eligible_observations": 0, "status": "no_country_qualified_name"}
        if same.empty:
            rows.append(entry)
            continue
        _, _, metres = geod.inv(
            np.full(len(same), location.world_lon), np.full(len(same), location.world_lat),
            same.longitude.to_numpy(), same.latitude.to_numpy(),
        )
        same["center_distance_km"] = metres / 1000
        nearby = same.loc[same.center_distance_km.le(DISTANCE_KM)].copy()
        entry["nearby_name_matches"] = len(nearby)
        dated = nearby.loc[nearby.year.between(YEAR_MIN, YEAR_MAX)]
        entry["dated_matches"] = len(dated)
        if nearby.empty:
            entry["status"] = "no_verified_center_within_35_km"
        elif dated.empty:
            entry["status"] = "outside_2010_2024"
        else:
            text = dated.DataSource.fillna("") + " " + dated.DataLink.fillna("")
            eligible = dated.loc[
                dated.DataSource.fillna("").str.strip().ne("")
                & dated.DataLink.fillna("").str.strip().str.match(r"https?://", case=False)
                & ~text.str.contains(r"numbeo|environmental insights explorer|google eie|synthetic|modelled|modeled",
                                     case=False, regex=True)
                & dated[SHARES].ge(0).all(axis=1) & dated[SHARES].le(1).all(axis=1)
                & dated[SHARES].sum(axis=1).sub(1).abs().le(.02)
            ]
            entry["eligible_observations"] = len(eligible)
            if eligible.empty:
                entry["status"] = "no_linked_independent_complete_observation"
            elif eligible.CityID.nunique() != 1:
                entry["status"] = "ambiguous_source_metro"
            else:
                latest = eligible.loc[eligible.year.eq(eligible.year.max())]
                if len(latest[SHARES].drop_duplicates()) != 1:
                    entry["status"] = "conflicting_latest_observations"
                else:
                    row = latest.sort_values("ObsID").iloc[0]
                    entry.update(status="matched", source_city=row.City, source_metro_id=row.CityID,
                                 source_obs_id=row.ObsID, source_year=int(row.year), source=row.DataSource.strip(),
                                 source_link=row.DataLink.strip(), distance_km=row.center_distance_km,
                                 private_motorized_share=row.Car, public_transport_share=row.Bus,
                                 active_share=row.Active)
        rows.append(entry)
    crosswalk = pd.DataFrame(rows).set_index("city_id")
    matched = crosswalk.status.eq("matched")
    if matched.any():
        duplicated = crosswalk.loc[matched, "source_metro_id"].duplicated(keep=False)
        crosswalk.loc[duplicated.index[duplicated], "status"] = "source_metro_shared_by_targets"
    return crosswalk


def run_matched(cohort, outer, baseline, augmented, matched):
    results = []
    for fold in range(5):
        train = outer.index[outer.ne(fold) & matched]
        test = outer.index[outer.eq(fold) & matched]
        if not len(test):
            continue
        weights = country_weights(cohort.loc[train, "country"])
        target = cohort.loc[train, TARGET]
        row = pd.DataFrame(index=test).assign(fold=fold)
        for name, design in (("matched_baseline", baseline), ("mode_share", augmented)):
            fit, valid = preprocess(design, train, test)
            row[name] = estimator(TREES).fit(fit, target, sample_weight=weights).predict(valid)
        results.append(row)
        print(f"Mode-share fold {fold + 1}/5: {len(train)} train, {len(test)} held out", flush=True)
    joined = pd.concat(results)
    if not joined.index.is_unique or set(joined.index) != set(matched.index[matched]):
        raise ValueError("Expected one held-out prediction for each matched city")
    return joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    work = Path("dataset/outputs/traffic-index-accuracy")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--source", type=Path, default=work / "mode-share/source/ModalShare.csv")
    parser.add_argument("--prior-run", type=Path, default=work / "experiments-0-1")
    parser.add_argument("--cache", type=Path, default=work / "cache")
    parser.add_argument("--output", type=Path, default=work / "mode-share/run")
    args = parser.parse_args()

    manifest = json.loads((args.prior_run / "manifest.json").read_text())
    for name, expected in manifest["input_hashes"].items():
        if file_hash(args.dataset / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    cohort = load_cohort(args.dataset)
    coords = pd.read_csv(args.dataset / "processed/city_manifest.csv", index_col="city_id")
    source = pd.read_csv(args.source)
    crosswalk = audited_crosswalk(cohort, coords, source)
    matched = crosswalk.status.eq("matched")
    print(crosswalk.status.value_counts().to_string(), flush=True)
    if not matched.any() or not matched.loc[cohort[TARGET].ge(240)].any():
        raise ValueError("No eligible high-index mode-share cases")

    frozen = pd.read_csv(args.prior_run / "outer_folds.csv", index_col="city_id")
    outer = frozen.loc[cohort.index, "country_fold"]
    validate_folds(cohort, outer, 5, country_disjoint=True)
    original = pd.read_csv(args.prior_run / "experiment_1_predictions.csv", index_col="city_id")
    if not original.index.is_unique or set(original.index) != set(cohort.index):
        raise ValueError("Experiment 1 predictions have an unexpected cohort")
    original = original.loc[cohort.index]
    if not original.fold.equals(outer) or not original[TARGET].equals(cohort[TARGET]):
        raise ValueError("Experiment 1 predictions differ in city folds or labels")

    graph, _ = graph_features(args.dataset, cohort, args.cache, workers=1)
    panel = transform_panels(graph, cohort[list(CONTEXT)])["quantity"]
    with threadpool_limits(limits=1):
        pair = run_matched(cohort, outer, panel, panel.join(crosswalk[MODEL_FEATURES]), matched)
    all_predictions = original[[BASELINE, "fold"]].rename(columns={BASELINE: "full_baseline"})
    all_predictions["mode_share_when_available"] = pair.mode_share.reindex(cohort.index).fillna(
        all_predictions.full_baseline
    )
    pair = pair.join(all_predictions[["full_baseline"]])
    complete_metrics = metric_table(pair, cohort, ["matched_baseline", "mode_share", "full_baseline"])
    full_metrics = metric_table(all_predictions, cohort, ["full_baseline", "mode_share_when_available"])
    high = cohort[TARGET].ge(240)
    comparisons = []
    for rows, pairs, scope in (
        (pair, [("matched_baseline", "mode_share"), ("full_baseline", "mode_share")], "matched"),
        (all_predictions, [("full_baseline", "mode_share_when_available")], "all_189"),
    ):
        for name, subset in ((scope, rows), (f"{scope}_high_index", rows.loc[high.reindex(rows.index)])):
            comparisons.append(paired_report(subset, cohort, pairs)[1].assign(scope=name, cities=len(subset)))
    paired = pd.concat(comparisons, ignore_index=True)

    args.output.mkdir(parents=True, exist_ok=False)
    info = cohort[[TARGET, "city", "country"]].join(crosswalk[["status"]])
    crosswalk.to_csv(args.output / "coverage.csv")
    pair.join(info).to_csv(args.output / "matched_predictions.csv")
    all_predictions.join(info).to_csv(args.output / "full_predictions.csv")
    complete_metrics.to_csv(args.output / "matched_metrics.csv", index=False)
    full_metrics.to_csv(args.output / "full_metrics.csv", index=False)
    paired.to_csv(args.output / "paired.csv", index=False)
    pin = args.source.with_name("abc_commit.txt")
    write_json(args.output / "manifest.json", {
        "runner_hash": file_hash(Path(__file__)), "mode_source_hash": file_hash(args.source),
        "source_commit": pin.read_text(encoding="utf-8-sig").strip() if pin.is_file() else None,
        "outer_folds_hash": file_hash(args.prior_run / "outer_folds.csv"),
        "incumbent_predictions_hash": file_hash(args.prior_run / "experiment_1_predictions.csv"),
        "observation_years": [YEAR_MIN, YEAR_MAX], "center_distance_limit_km": DISTANCE_KM,
        "inputs_added": MODEL_FEATURES, "cities": len(cohort), "matched_cities": int(matched.sum()),
    })
    print(complete_metrics.to_string(index=False), flush=True)
    print(full_metrics.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
