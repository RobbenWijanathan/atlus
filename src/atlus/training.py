"""Development-only model selection followed by one locked holdout evaluation."""

import json
import importlib.metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import file_hash, fingerprint, manifest_fingerprint, write_json
from .evaluation import diagnostic_plots, prediction_table, regression_metrics
from .features import verify_cached_features
from .splits import cv_indices, partition_counts, validate_splits

DEFAULT_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def cv_rows(estimator, x, y, folds, name, alpha=None):
    rows = []
    for fold, (train, valid) in enumerate(folds):
        fitted = clone(estimator).fit(x[train], y[train])
        rows.append(dict(model=name, alpha=alpha, fold=fold,
                         **regression_metrics(y[valid], fitted.predict(x[valid]))))
    return rows


def mean_baseline_cv(manifest, assignments, output_dir):
    assignments = validate_splits(manifest, assignments, len(cv_indices(assignments)))
    dev = assignments.partition.to_numpy() == "development"
    y = manifest.traffic_index.to_numpy()[dev]
    rows = cv_rows(DummyRegressor(strategy="mean"), np.zeros((len(y), 1)), y,
                   cv_indices(assignments), "mean")
    result = pd.DataFrame(rows)
    result.to_csv(Path(output_dir) / "baseline_cv.csv", index=False)
    return result


def fit_models(manifest, assignments, features, output_dir, alphas=DEFAULT_ALPHAS):
    """Select alpha using CV MAE; refit on development only. No test predictions."""
    out = Path(output_dir)
    assignments = validate_splits(manifest, assignments, len(cv_indices(assignments)))
    verify_cached_features(manifest, features, out / "features.npz")
    if any(not np.isfinite(a) or a <= 0 for a in alphas) or not len(alphas):
        raise ValueError("Ridge alphas must be finite and positive")
    selection_config = dict(manifest=manifest_fingerprint(manifest),
                            splits=fingerprint(assignments.to_dict("records")),
                            features=file_hash(out / "features.npz"), alphas=list(alphas),
                            packages={name: importlib.metadata.version(name) for name in ["numpy", "scikit-learn", "joblib"]},
                            implementation=file_hash(Path(__file__)))
    selection_path = out / "selection.json"
    if selection_path.exists():
        saved = json.loads(selection_path.read_text())
        if saved["config"] != selection_config:
            raise ValueError("Run already has a different model selection. Use a new run; do not retune using test results.")
        for name in ["ridge.joblib", "mean.joblib"]:
            if file_hash(out / name) != saved["model_hashes"][name]:
                raise ValueError("Saved fitted model changed")
        return saved
    if (out / "metrics.json").exists():
        raise ValueError("A final evaluation exists without selection metadata; use a new run")
    dev = assignments.partition.to_numpy() == "development"
    x, y = features[dev], manifest.traffic_index.to_numpy()[dev]
    folds = cv_indices(assignments)
    rows = cv_rows(DummyRegressor(strategy="mean"), x, y, folds, "mean")
    for alpha in alphas:
        pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="svd"))
        rows.extend(cv_rows(pipeline, x, y, folds, "ridge", alpha))
    results = pd.DataFrame(rows)
    results.to_csv(out / "cv_results.csv", index=False)
    ridge_results = results[results.model == "ridge"]
    alpha_scores = ridge_results.groupby("alpha").mae.mean()
    best_alpha = float(alpha_scores.idxmin())
    selected = results[(results.model == "mean") | (results.alpha == best_alpha)]
    summary = selected.groupby("model")[["mae", "rmse", "r2"]].agg(["mean", "std"])
    summary.to_csv(out / "cv_summary.csv")
    for name, estimator in {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=best_alpha, solver="svd")),
                            "mean": DummyRegressor(strategy="mean")}.items():
        joblib.dump(estimator.fit(x, y), out / f"{name}.joblib")
    saved = dict(config=selection_config, best_alpha=best_alpha,
                 selection_metric="development CV MAE", cv_std="sample standard deviation across folds (ddof=1)",
                 model_hashes={name: file_hash(out / name) for name in ["ridge.joblib", "mean.joblib"]})
    write_json(selection_path, saved)
    return saved


def evaluate_final(manifest, assignments, features, output_dir):
    """Persist final results; identical reruns load them without reevaluating."""
    out = Path(output_dir)
    assignments = validate_splits(manifest, assignments, len(cv_indices(assignments)))
    selection = json.loads((out / "selection.json").read_text())
    verify_cached_features(manifest, features, out / "features.npz")
    if selection["config"]["manifest"] != manifest_fingerprint(manifest) or selection["config"]["splits"] != fingerprint(assignments.to_dict("records")):
        raise ValueError("Evaluation manifest/splits differ from selected model")
    if file_hash(out / "features.npz") != selection["config"]["features"]:
        raise ValueError("Features differ from selected model")
    for name, digest in selection["model_hashes"].items():
        if file_hash(out / name) != digest:
            raise ValueError("Fitted model differs from locked selection")
    result_path = out / "metrics.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    test = assignments.partition.to_numpy() == "test"
    metrics = dict(residual_definition="actual - predicted", best_alpha=selection["best_alpha"],
                   partitions=partition_counts(manifest, assignments).to_dict("index"), test={})
    cv = pd.read_csv(out / "cv_results.csv")
    selected = cv[(cv.model == "mean") | (cv.alpha == selection["best_alpha"])]
    metrics["development_cv"] = {name: {metric: {"mean": float(part[metric].mean()), "std": float(part[metric].std())}
                                                     for metric in ["mae", "rmse", "r2"]}
                                 for name, part in selected.groupby("model")}
    for name in ["mean", "ridge"]:
        model = joblib.load(out / f"{name}.joblib")
        predicted = model.predict(features[test])
        table = prediction_table(manifest.loc[test], predicted)
        metrics["test"][name] = regression_metrics(table.actual_traffic_index, predicted)
        table.to_csv(out / f"test_predictions_{name}.csv", index=False)
        table.nlargest(10, "absolute_error").to_csv(out / f"largest_errors_{name}.csv", index=False)
        diagnostic_plots(table, out, f"test_{name}")
    delta = metrics["test"]["mean"]["mae"] - metrics["test"]["ridge"]["mae"]
    metrics["comparison"] = dict(mae_improvement_over_mean=delta,
                                  outcome="Ridge beats mean baseline on test MAE" if delta > 0 else "Ridge does not beat mean baseline on test MAE")
    write_json(result_path, metrics)
    return metrics
