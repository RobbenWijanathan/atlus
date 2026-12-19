"""Compare DDL plus context with the frozen road model on identical country holdouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import file_hash, write_json
from .traffic_index_accuracy import (
    CONTEXT, TARGET, TREES, graph_features, load_cohort, metric_table, paired_report,
    transform_panels, validate_folds,
)
from .traffic_index_ddl_speed import FEATURES, baseline_forecast


def run_matched(cohort, outer, matched, designs):
    predictions = []
    for fold in range(5):
        train = outer.index[outer.ne(fold) & matched]
        test = outer.index[outer.eq(fold) & matched]
        rows = pd.DataFrame(index=test).assign(fold=fold)
        for name, design in designs.items():
            rows[name] = baseline_forecast(design, cohort, train, test)
        predictions.append(rows)
        print(f"Matched fold {fold + 1}/5: {len(train)} training and {len(test)} held-out cities",
              flush=True)
    result = pd.concat(predictions)
    if not result.index.is_unique or set(result.index) != set(matched.index[matched]):
        raise ValueError("Expected one out-of-fold prediction per matched city")
    return result


def score_pairs(cohort, matched_scores, full_scores):
    high_index = cohort[TARGET].ge(240)
    frames = []
    for cohort_name, forecasts, comparisons in (
        ("matched", matched_scores, [
            ("ddl_context", "ddl_context_roads"),
            ("ddl_context", "corrected_road"),
        ]),
        ("all", full_scores, [
            ("ddl_context_when_available", "corrected_road"),
        ]),
    ):
        for subset, scores in ((cohort_name, forecasts),
                               (f"{cohort_name}_high", forecasts.loc[high_index.reindex(forecasts.index)])):
            _, paired = paired_report(scores, cohort, comparisons)
            frames.append(paired.assign(scope=subset, cities=len(scores),
                                        countries=cohort.loc[scores.index, "country"].nunique()))
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("dataset/outputs/traffic-index-accuracy")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--prior-run", type=Path, default=root / "experiments-0-1")
    parser.add_argument("--correction-run", type=Path, default=root / "ddl-speed/run")
    parser.add_argument("--cache", type=Path, default=root / "cache")
    parser.add_argument("--output", type=Path, default=root / "ddl-vs-road")
    args = parser.parse_args()

    prior_manifest = json.loads((args.prior_run / "manifest.json").read_text())
    for path, expected in prior_manifest["input_hashes"].items():
        if file_hash(args.dataset / path) != expected:
            raise ValueError(f"Frozen development input changed: {path}")
    correction_manifest = json.loads((args.correction_run / "manifest.json").read_text())
    for path, expected in correction_manifest["prior_hashes"].items():
        if file_hash(args.prior_run / path) != expected:
            raise ValueError(f"Frozen correction reference changed: {path}")

    cohort = load_cohort(args.dataset)
    outer = pd.read_csv(args.prior_run / "outer_folds.csv", index_col="city_id").loc[cohort.index, "country_fold"]
    validate_folds(cohort, outer, 5, country_disjoint=True)
    coverage = pd.read_csv(args.correction_run / "coverage.csv", index_col="city_id").loc[cohort.index]
    competitor = pd.read_csv(args.correction_run / "predictions.csv", index_col="city_id").loc[cohort.index]
    if not competitor.index.is_unique or not competitor.fold.equals(outer) or not competitor[TARGET].equals(cohort[TARGET]):
        raise ValueError("Corrected-road predictions no longer match the frozen folds and labels")
    matched = coverage.status.eq("matched")
    if not matched.equals(competitor.status.eq("matched")):
        raise ValueError("The correction coverage and prediction files disagree")
    if not np.isfinite(coverage.loc[matched, FEATURES].to_numpy()).all():
        raise ValueError("Verified coverage has incomplete DDL features")
    if (int(matched.sum()), int((matched & cohort[TARGET].ge(240)).sum())) != (152, 13):
        raise ValueError("Expected the frozen 152-city DDL coverage, including 13 high-index cities")
    original = pd.read_csv(args.prior_run / "experiment_1_predictions.csv", index_col="city_id").loc[cohort.index]
    np.testing.assert_allclose(competitor.baseline, original.quantity_extra_trees, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(competitor.loc[~matched, "ddl_selected"], competitor.loc[~matched, "baseline"])

    graph, _ = graph_features(args.dataset, cohort, args.cache, workers=1)
    panels = transform_panels(graph, cohort[list(CONTEXT)])
    designs = {
        "ddl_context": panels["context"].join(coverage[FEATURES]),
        "ddl_context_roads": panels["quantity"].join(coverage[FEATURES]),
    }
    with threadpool_limits(limits=1):
        fitted = run_matched(cohort, outer, matched, designs)
    matched_predictions = fitted.join(competitor.ddl_selected.rename("corrected_road"))
    all_predictions = pd.DataFrame({
        "corrected_road": competitor.ddl_selected,
        "ddl_context_when_available": fitted.ddl_context.reindex(cohort.index).fillna(competitor.ddl_selected),
        "fold": outer,
    })
    matched_models = ["ddl_context", "ddl_context_roads", "corrected_road"]
    full_models = ["corrected_road", "ddl_context_when_available"]
    matched_metrics = metric_table(matched_predictions, cohort, matched_models)
    full_metrics = metric_table(all_predictions, cohort, full_models)
    paired = score_pairs(cohort, matched_predictions, all_predictions)

    args.output.mkdir(parents=True, exist_ok=False)
    details = cohort[["city", "country", TARGET]].join(coverage[["status"]])
    matched_predictions.join(details).to_csv(args.output / "matched_predictions.csv")
    all_predictions.join(details).to_csv(args.output / "full_predictions.csv")
    matched_metrics.to_csv(args.output / "matched_metrics.csv", index=False)
    full_metrics.to_csv(args.output / "full_metrics.csv", index=False)
    paired.to_csv(args.output / "paired.csv", index=False)
    write_json(args.output / "manifest.json", {
        "runner_sha256": file_hash(Path(__file__)),
        "outer_folds_sha256": file_hash(args.prior_run / "outer_folds.csv"),
        "correction_coverage_sha256": file_hash(args.correction_run / "coverage.csv"),
        "corrected_predictions_sha256": file_hash(args.correction_run / "predictions.csv"),
        "features": {name: design.columns.tolist() for name, design in designs.items()},
        "model": {"family": TREES.family, "settings": TREES.settings, "trees": 500},
        "comparison": "Frozen corrected road recipe, plus paired controls on matched training cities",
        "fallback": "Unchanged corrected-road predictions on cities without DDL coverage",
    })
    print("Matched cities\n", matched_metrics.to_string(index=False), flush=True)
    print("All cities with fallback\n", full_metrics.to_string(index=False), flush=True)
    print("Paired results\n", paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
