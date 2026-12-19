"""Experiment 2: test whether reweighting high-index examples in forest leaves helps."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import file_hash, write_json
from .traffic_index_accuracy import (
    COMPONENTS, CONTEXT, TARGET, TREES, country_weights, estimator, graph_features,
    load_cohort, metric_table, preprocess, transform_panels, validate_folds,
)

THRESHOLD = 240
MULTIPLIERS = (1.0, 1.5, 2.0, 3.0, 4.0)
TOLERANCE = 1e-10
BASELINE_COLUMN = "quantity_extra_trees"


def leaf_predictions(model, arrays, target, weights, components=None):
    """Replay terminal-node means with fixed splits and optional tail upweighting."""
    fit, test = arrays
    train_leaves, test_leaves = model.apply(fit), model.apply(test)
    tail = target >= THRESHOLD
    forecasts = np.zeros((len(test), len(MULTIPLIERS)))
    support = np.zeros(len(test))
    share = np.zeros(len(test))
    above = np.zeros(len(test))
    largest = np.full(len(test), -np.inf)
    contributions = None if components is None else np.zeros((len(test), components.shape[1]))

    for tree, fitted_tree in enumerate(model.estimators_):
        train_assignment, test_assignment = train_leaves[:, tree], test_leaves[:, tree]
        size = fitted_tree.tree_.node_count

        def by_leaf(value):
            return np.bincount(train_assignment, weights=value, minlength=size)[test_assignment]

        base_weight = by_leaf(weights)
        base_sum = by_leaf(weights * target)
        tail_weight = by_leaf(weights * tail)
        tail_sum = by_leaf(weights * target * tail)
        for column, multiplier in enumerate(MULTIPLIERS):
            extra = multiplier - 1
            forecasts[:, column] += (base_sum + extra * tail_sum) / (base_weight + extra * tail_weight)
        tree_prediction = base_sum / base_weight
        support += tail_weight > 0
        share += tail_weight / base_weight
        above += tree_prediction >= THRESHOLD
        largest = np.maximum(largest, tree_prediction)
        if contributions is not None:
            for column in range(components.shape[1]):
                contributions[:, column] += by_leaf(weights * components[:, column]) / base_weight

    tree_count = len(model.estimators_)
    forecasts /= tree_count
    np.testing.assert_allclose(forecasts[:, 0], model.predict(test), rtol=0, atol=1e-10)
    diagnostics = pd.DataFrame({
        "trees_with_high_label_share": support / tree_count,
        "mean_high_label_weight_share": share / tree_count,
        "trees_predicting_at_least_240_share": above / tree_count,
        "max_single_tree_prediction": largest,
    })
    if contributions is not None:
        contributions /= tree_count
        np.testing.assert_allclose(contributions.sum(axis=1), forecasts[:, 0], rtol=0, atol=.10)
        for column, component in enumerate(COMPONENTS):
            diagnostics[f"baseline_{component}"] = contributions[:, column]
    return pd.DataFrame(forecasts, columns=MULTIPLIERS), diagnostics


def fit_and_replay(cohort, panel, train, test, *, diagnose=False):
    training = cohort.loc[train]
    arrays = preprocess(panel, train, test)
    target = training[TARGET].to_numpy()
    weights = country_weights(training.country)
    model = estimator(TREES).fit(arrays[0], target, sample_weight=weights)
    components = training[list(COMPONENTS)].to_numpy() if diagnose else None
    forecasts, diagnostics = leaf_predictions(model, arrays, target, weights, components)
    return forecasts.set_axis(test), diagnostics.set_axis(test)


def choose_multiplier(predictions, target, country):
    errors = predictions.sub(target, axis=0).abs()
    tail = target.ge(THRESHOLD)
    if not tail.any():
        raise ValueError("No high-index examples in pooled inner validation")
    scores = pd.DataFrame({
        "inner_country_mae": errors.groupby(country).mean().mean(),
        "inner_city_mae": errors.mean(),
        "inner_high_mae": errors.loc[tail].mean(),
    }).rename_axis("multiplier")
    no_loss = (
        scores.inner_country_mae.le(scores.loc[1, "inner_country_mae"] + TOLERANCE)
        & scores.inner_city_mae.le(scores.loc[1, "inner_city_mae"] + TOLERANCE)
    )
    scores["eligible"] = no_loss
    order = scores.loc[no_loss].reset_index().sort_values(["inner_high_mae", "multiplier"])
    return float(order.iloc[0].multiplier), scores


def evaluate(predictions, cohort):
    columns = ["baseline", "tail_reweighted", "fixed_2x"]
    metrics = metric_table(predictions, cohort, columns)
    labels = cohort.loc[predictions.index, TARGET]
    absolute_errors = predictions[columns].sub(labels, axis=0).abs()
    rows = []
    for scope, mask in (("overall", labels.notna()), ("below_240", labels.lt(THRESHOLD)),
                        ("at_least_240", labels.ge(THRESHOLD))):
        errors = absolute_errors.loc[mask]
        by_country = errors.groupby(cohort.loc[errors.index, "country"]).mean()
        rng = np.random.default_rng(42)
        boot = rng.integers(len(by_country), size=(10000, len(by_country)))
        for variant in columns[1:]:
            country_delta = by_country.baseline - by_country[variant]
            city_delta = errors.baseline - errors[variant]
            interval = np.quantile(country_delta.to_numpy()[boot].mean(axis=1), [.025, .975])
            rows.append(dict(scope=scope, model=variant, cities=len(errors), countries=len(by_country),
                             country_mae_gain=country_delta.mean(), city_mae_gain=city_delta.mean(),
                             country_interval_low=interval[0], country_interval_high=interval[1],
                             cities_helped=int((city_delta > TOLERANCE).sum()),
                             cities_hurt=int((city_delta < -TOLERANCE).sum())))
    return metrics, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("dataset/outputs/traffic-index-accuracy")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--prior-run", type=Path, default=root / "experiments-0-1")
    parser.add_argument("--cache", type=Path, default=root / "cache")
    parser.add_argument("--output", type=Path, default=root / "experiment-2")
    args = parser.parse_args()
    prior = args.prior_run
    source_manifest = json.loads((prior / "manifest.json").read_text(encoding="utf-8"))
    for path, recorded in source_manifest["input_hashes"].items():
        if file_hash(args.dataset / path) != recorded:
            raise ValueError(f"Dataset changed since Experiment 1: {path}")
    cohort = load_cohort(args.dataset)
    outer = pd.read_csv(prior / "outer_folds.csv", index_col="city_id").loc[cohort.index, "country_fold"]
    inner_map = pd.read_csv(prior / "inner_folds.csv", index_col="city_id")
    prior_predictions = pd.read_csv(prior / "experiment_1_predictions.csv", index_col="city_id")
    if not prior_predictions.index.is_unique or set(prior_predictions.index) != set(cohort.index):
        raise ValueError("Invalid saved Experiment 1 cohort")
    if not prior_predictions.loc[cohort.index, "fold"].equals(outer):
        raise ValueError("Saved predictions do not match frozen outer folds")
    validate_folds(cohort, outer, 5, country_disjoint=True)
    graph, _ = graph_features(args.dataset, cohort, args.cache, workers=1)
    panel = transform_panels(graph, cohort[list(CONTEXT)])["quantity"]

    results, settings = [], []
    with threadpool_limits(limits=1):
        for fold in range(5):
            train, test = outer.index[outer.ne(fold)], outer.index[outer.eq(fold)]
            inner = inner_map.loc[inner_map.outer_fold.eq(fold), "inner_fold"]
            if not inner.index.is_unique or set(inner.index) != set(train):
                raise ValueError(f"Invalid saved inner assignments for outer fold {fold}")
            inner = inner.reindex(train)
            validate_folds(cohort.loc[train], inner, 4, country_disjoint=True)
            inner_predictions = []
            for split in range(4):
                fit, validate = inner.index[inner.ne(split)], inner.index[inner.eq(split)]
                forecasts, _ = fit_and_replay(cohort, panel, fit, validate)
                inner_predictions.append(forecasts)
            choice, scores = choose_multiplier(pd.concat(inner_predictions).loc[train],
                                               cohort.loc[train, TARGET], cohort.loc[train, "country"])
            settings.append(scores.reset_index().assign(fold=fold, selected_multiplier=choice))
            outer_predictions, diagnostics = fit_and_replay(cohort, panel, train, test, diagnose=True)
            np.testing.assert_allclose(outer_predictions[1], prior_predictions.loc[test, BASELINE_COLUMN],
                                       rtol=0, atol=1e-10)
            results.append(pd.DataFrame({
                "baseline": outer_predictions[1], "tail_reweighted": outer_predictions[choice],
                "fixed_2x": outer_predictions[2], "fold": fold, "multiplier": choice,
                "high_labels_in_training": int(cohort.loc[train, TARGET].ge(THRESHOLD).sum()),
            }).join(diagnostics))
            print(f"Completed held-out fold {fold + 1}/5: multiplier {choice:g}", flush=True)

    predictions = pd.concat(results)
    if not predictions.index.is_unique or set(predictions.index) != set(cohort.index):
        raise ValueError("Expected a single Experiment 2 forecast per city")
    metrics, paired = evaluate(predictions, cohort)
    args.output.mkdir(parents=True, exist_ok=False)
    predictions.join(cohort[["city", "country", TARGET, *COMPONENTS]]).to_csv(args.output / "predictions.csv")
    pd.concat(settings).to_csv(args.output / "inner_selection.csv", index=False)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    paired.to_csv(args.output / "paired.csv", index=False)
    write_json(args.output / "manifest.json", {
        "runner_sha256": file_hash(Path(__file__)), "threshold": THRESHOLD,
        "multipliers": MULTIPLIERS, "fixed_diagnostic_multiplier": 2,
        "selection_rule": "Lowest inner high-index city MAE subject to no increase in country or city MAE",
        "prior_files": {name: file_hash(prior / name) for name in (
            "manifest.json", "outer_folds.csv", "inner_folds.csv", "experiment_1_predictions.csv",
        )},
        "base_runner_sha256": file_hash(Path(__file__).with_name("traffic_index_accuracy.py")),
        "base_recipe": BASELINE_COLUMN,
    })
    print(metrics.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
