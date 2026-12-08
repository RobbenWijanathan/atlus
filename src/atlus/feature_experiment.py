"""Engineered graph features: common geographic folds, nested selection, persistent results."""

import importlib.metadata
import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

from .data import file_hash, fingerprint, write_json
from .feature_models import FeaturePreprocessor, predict_mlp, save_feature_model, train_mlp
from .graph_data import GraphValidationError, align_manifest
from .graph_experiment import (find_compatible_run, inner_split, lock_json, make_folds, metrics,
                               prediction_table, seal, source_info, verify_seal, write_regression_interpretation)
from .graph_statistics import (FEATURE_NAMES, cached_features, extraction_code_hash, extraction_versions,
                               feature_matrix, feature_schema)
from .prepare_data import load_prepared_dataset

DEFAULTS = dict(seed=42, cv_folds=5, batch_size=16, max_epochs=300, patience=30,
                centrality_samples=128, inner_fraction=.2, importance_repeats=3)
MODEL_NAMES = ("mean", "median", "ridge", "extra_trees", "mlp")
RIDGE_GRID = {"model__alpha": [1.0, 10.0, 100.0, 1000.0]}
TREE_GRID = {"model__min_samples_leaf": [2, 5, 10], "model__max_depth": [8, None]}


def packages():
    result = extraction_versions()
    for name in ("scikit-learn", "joblib", "matplotlib", "torch"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "unavailable"
    return result


def implementation_hash():
    names = ("feature_experiment.py", "feature_models.py", "graph_experiment.py", "graph_data.py", "prepare_data.py")
    return fingerprint(dict(extraction=extraction_code_hash(), **{
        name: Path(__file__).with_name(name).read_text(encoding="utf-8") for name in names}))


def validate_folds(manifest, folds):
    if folds.city_id.duplicated().any() or set(folds.city_id) != set(manifest.city_id):
        raise ValueError("Fold city IDs differ from the comparison cohort")
    aligned = folds.set_index("city_id").loc[manifest.city_id].reset_index()
    numeric = pd.to_numeric(aligned.fold, errors="raise")
    if (numeric < 0).any() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError("Invalid fold numbers")
    aligned["fold"] = numeric.astype(int)
    if aligned.split_group.tolist() != manifest.split_group.tolist():
        raise ValueError("Saved/current geographic groups differ")
    if aligned.groupby("split_group").fold.nunique().max() > 1:
        raise ValueError("Geographic groups cross outer folds")
    if set(aligned.fold) != set(range(aligned.fold.nunique())) or aligned.fold.nunique() < 3:
        raise ValueError("Need at least three consecutive outer folds")
    return aligned


def previous_gnn(manifest, directory, cv_folds):
    """Verify provenance before reusing folds or comparing historical predictions."""
    if directory is None or not Path(directory).exists():
        return None, None, dict(status="absent", direct_comparison=False,
            note="New deterministic group folds; historical notebook scores are context only")
    directory = Path(directory)
    required = ["comparison_manifest.csv", "folds.csv", "run.json"]
    if any(not (directory / name).is_file() for name in required):
        raise ValueError("Incomplete previous GNN run; supply its complete artifacts or explicitly set PREVIOUS_GNN_RUN=None")
    old = pd.read_csv(directory / "comparison_manifest.csv", keep_default_na=False)
    recorded = pd.DataFrame(json.loads((directory / "run.json").read_text())["manifest"])
    columns = ["city_id", "graph_path", "graph_sha256", "traffic_index", "split_group"]
    expected = manifest[columns].sort_values("city_id").reset_index(drop=True)
    for table in (old, recorded):
        if table.city_id.duplicated().any() or set(table.city_id) != set(expected.city_id):
            raise ValueError("Previous GNN cities differ; review provenance or set PREVIOUS_GNN_RUN=None for a new protocol")
        aligned = table.set_index("city_id").loc[expected.city_id].reset_index()[columns]
        if not aligned.equals(expected):
            raise ValueError("Previous GNN graphs, targets or groups changed; direct reuse is unsafe")
    folds = validate_folds(manifest, pd.read_csv(directory / "folds.csv"))
    if folds.fold.nunique() != cv_folds:
        raise ValueError("CV_FOLDS differs from saved GNN folds; choose the saved count or an explicit new protocol")
    hashes = {name: file_hash(directory / name) for name in required}
    predictions = None
    if (directory / "oof_predictions.csv").exists():
        name = "oof_predictions.csv"
        hashes[name] = file_hash(directory / name)
        raw = pd.read_csv(directory / name)
        predictions = raw.loc[raw.model.eq("gnn")].copy()
        check_predictions(predictions, manifest, folds, ["gnn"])
    return folds, predictions, dict(status="compatible", directory=str(directory), file_sha256=hashes,
        direct_comparison=predictions is not None,
        note="Same input graphs, target values and outer folds; all scores are internal development estimates")


def check_predictions(predictions, rows, folds, models):
    if len(predictions) != len(rows) * len(models) or predictions.duplicated(["city_id", "model"]).any():
        raise ValueError("Unexpected/duplicate prediction rows")
    for name in models:
        part = predictions.loc[predictions.model.eq(name)].set_index("city_id")
        if set(part.index) != set(rows.city_id):
            raise ValueError("Models do not share the same prediction cohort")
        part = part.loc[rows.city_id]
        expected_folds = folds.set_index("city_id").loc[rows.city_id]
        if (not np.allclose(part.actual_traffic_index, rows.traffic_index, rtol=0, atol=1e-9)
                or not np.array_equal(part.fold, expected_folds.fold)
                or part.split_group.tolist() != rows.split_group.tolist()
                or not np.isfinite(part.predicted_traffic_index).all()
                or not np.allclose(part.residual, part.actual_traffic_index - part.predicted_traffic_index)
                or not np.allclose(part.absolute_error, np.abs(part.residual))):
            raise ValueError("Predictions, labels or folds are misaligned")


def feature_quality(raw):
    x = feature_matrix(raw)
    return pd.DataFrame(dict(feature=x.columns, missing_count=x.isna().sum().values,
        missing_fraction=x.isna().mean().values, distinct_nonmissing=x.nunique(dropna=True).values,
        constant_or_all_missing=x.nunique(dropna=True).le(1).values))


def start_feature_experiment(dataset_root, output_root=None, settings=None, resume=True, run_id=None,
                             previous_gnn_run="auto", device=None):
    root = Path(dataset_root).resolve()
    output = Path(output_root or root / "outputs/graph_features").resolve()
    if not output.is_relative_to(root / "outputs"):
        raise ValueError("OUTPUT_ROOT must be inside DATASET_ROOT/outputs")
    settings = {**DEFAULTS, **(settings or {})}
    if set(settings) != set(DEFAULTS):
        raise ValueError("Unknown experiment settings")
    for key in ("cv_folds", "batch_size", "max_epochs", "patience", "centrality_samples"):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings["importance_repeats"] < 0 or not 0 < settings["inner_fraction"] < 1:
        raise ValueError("Invalid importance/inner-split settings")
    manifest = align_manifest(root, load_prepared_dataset(root))
    if previous_gnn_run == "auto":
        previous_gnn_run = find_compatible_run(root, "graph_gnn", manifest, settings)
    prior_folds, prior_predictions, prior_info = previous_gnn(manifest, previous_gnn_run, settings["cv_folds"])
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"  # Feature extraction works without torch; full fitting requires it.
    extraction = dict(samples=settings["centrality_samples"], seed=settings["seed"])
    config = dict(settings=settings, extraction=extraction, schema=feature_schema(), manifest=manifest.to_dict("records"),
        prepared_metadata_sha256=file_hash(root / "processed/metadata.json"), source=source_info(),
        code_sha256=implementation_hash(), packages=packages(), device=device, previous_gnn=prior_info,
        grids=dict(ridge=RIDGE_GRID, extra_trees=TREE_GRID), mlp="32/16 hidden units; dropout .1; Adam lr=.001 weight_decay=.001; L1 loss")
    if run_id is None:
        run_id = "run_" + fingerprint(config)[:12] if resume else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:6]
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("RUN_ID must be a simple folder name")
    run = output / run_id
    if run.exists() and (not resume or not (run / "run.json").is_file()):
        raise ValueError("Existing/unrecognized run; choose a fresh RUN_ID or resume a compatible run")
    run.mkdir(parents=True, exist_ok=True)
    lock_json(run / "run.json", config)
    write_json(run / "packages.json", config["packages"])
    write_json(run / "feature_schema.json", feature_schema())
    write_json(run / "previous_gnn.json", prior_info)
    raw, kept, exclusions, audits = [], [], [], []
    repeated = set(manifest.loc[manifest.graph_sha256.duplicated(keep=False), "graph_sha256"])
    for i, record in enumerate(manifest.to_dict("records"), 1):
        path = (root / record["graph_path"]).resolve()
        if not path.is_relative_to(root) or path.stem != record["city_id"]:
            raise ValueError("Unsafe/misaligned source graph path")
        try:
            if record["graph_sha256"] in repeated:
                raise GraphValidationError("Byte-identical graph assigned to multiple cities; review identity")
            features, audit = cached_features(path, run / "cache", record["city_id"], record["graph_sha256"], **extraction)
            raw.append(dict(city_id=record["city_id"], **features))
            kept.append(record)
            audits.append(dict(city_id=record["city_id"], **audit))
        except GraphValidationError as exc:
            exclusions.append(dict(city_id=record["city_id"], graph_path=record["graph_path"], reason=str(exc)))
        if i % 10 == 0 or i == len(manifest):
            print(f"Extracted/cached {i}/{len(manifest)} cities", flush=True)
    pd.DataFrame(exclusions, columns=["city_id", "graph_path", "reason"]).to_csv(run / "exclusions.csv", index=False)
    if not kept:
        raise ValueError("No valid graphs; inspect exclusions.csv")
    cohort, raw = pd.DataFrame(kept), pd.DataFrame(raw)
    folds = make_folds(cohort, settings["cv_folds"]) if prior_folds is None else prior_folds[prior_folds.city_id.isin(cohort.city_id)].copy()
    folds = validate_folds(cohort, folds)
    exact_cohort = len(cohort) == len(manifest)
    if prior_predictions is not None and not exact_cohort:
        prior_info.update(direct_comparison=False, note="Exclusions changed training cohorts; old GNN remains historical context only")
        prior_predictions = None
    write_json(run / "previous_gnn.json", prior_info)
    if prior_predictions is not None:
        prior_predictions.to_csv(run / "previous_gnn_predictions.csv", index=False)
    lock_json(run / "cohort_and_folds.json", dict(cohort=cohort.to_dict("records"), folds=folds.to_dict("records")))
    cohort.to_csv(run / "comparison_manifest.csv", index=False)
    folds.to_csv(run / "folds.csv", index=False)
    raw.to_csv(run / "raw_features.csv", index=False)
    feature_quality(raw).to_csv(run / "feature_quality.csv", index=False)
    write_json(run / "graph_audits.json", audits)
    x = feature_matrix(raw)
    x.corr().to_csv(run / "feature_correlations.csv")  # Descriptive X-only report; never used for feature selection.
    write_json(run / "audit.json", dict(input_cities=len(manifest), cities=len(cohort), groups=int(cohort.split_group.nunique()),
        feature_count=len(FEATURE_NAMES), exclusions=exclusions, previous_gnn=prior_info,
        protocol="Internal group CV; previously inspected cities; nested training-only model selection; no independent confirmation"))
    print(f"Run: {run}\n{len(cohort)} cities, {cohort.split_group.nunique()} groups, {len(FEATURE_NAMES)} graph features")
    return dict(root=root, run=run, cohort=cohort, raw_features=raw, x=x, folds=folds, settings=settings,
                extraction=extraction, device=device, previous_predictions=prior_predictions)


def estimator(name, seed):
    model = Ridge() if name == "ridge" else ExtraTreesRegressor(n_estimators=200, random_state=seed, n_jobs=1)
    return Pipeline([("features", FeaturePreprocessor()), ("model", model)])


def tune_estimator(name, x, y, rows, settings, directory):
    count = min(3, rows.split_group.nunique())
    if count < 2:
        raise ValueError("Need two training groups for inner model selection")
    cv = list(GroupKFold(count).split(x, y, groups=rows.split_group))
    assignments = []
    for fold, (train, valid) in enumerate(cv):
        if set(rows.iloc[train].split_group) & set(rows.iloc[valid].split_group):
            raise ValueError("Inner model-selection groups overlap")
        assignments.extend(dict(city_id=city, fold=fold) for city in rows.iloc[valid].city_id)
    pd.DataFrame(assignments).to_csv(directory / f"{name}_inner_folds.csv", index=False)
    search = GridSearchCV(estimator(name, settings["seed"]), RIDGE_GRID if name == "ridge" else TREE_GRID,
                          scoring="neg_mean_absolute_error", cv=cv, refit=True, n_jobs=1, error_score="raise")
    search.fit(x, y)
    pd.DataFrame(search.cv_results_).to_csv(directory / f"{name}_inner_scores.csv", index=False)
    return search.best_estimator_, search.best_params_


def summarize_predictions(predictions, rows, run):
    records = []
    for (name, fold), part in predictions.groupby(["model", "fold"], sort=True):
        records.append(dict(model=name, fold=int(fold), cities=len(part), groups=int(part.split_group.nunique()),
                            **metrics(part.actual_traffic_index, part.predicted_traffic_index)))
    scores = pd.DataFrame(records)
    scores.to_csv(run / "fold_metrics.csv", index=False)
    summary = scores.groupby("model")[["mae", "rmse", "r2"]].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary["cities"], summary["groups"] = len(rows), rows.split_group.nunique()
    for name, part in predictions.groupby("model"):
        for key, value in metrics(part.actual_traffic_index, part.predicted_traffic_index).items():
            summary.loc[name, f"pooled_oof_{key}"] = value
    summary.to_csv(run / "model_comparison.csv")
    paired = scores.pivot(index="fold", columns="model", values="mae")
    for name in paired.columns.tolist():
        if name != "mlp":
            paired[f"mlp_minus_{name}"] = paired.mlp - paired[name]
    paired.to_csv(run / "paired_fold_mae.csv")
    predictions.to_csv(run / "oof_predictions.csv", index=False)
    predictions.sort_values("absolute_error", ascending=False).groupby("model", sort=False).head(10).to_csv(run / "largest_errors.csv", index=False)
    bias = []
    for name, part in predictions.groupby("model"):
        for lower, upper in [(-np.inf, 120), (120, 180), (180, 240), (240, np.inf)]:
            group = part[part.actual_traffic_index.ge(lower) & part.actual_traffic_index.lt(upper)]
            bias.append(dict(model=name, actual_bin=f"[{lower},{upper})", cities=len(group),
                mae=group.absolute_error.mean(), mean_residual=group.residual.mean(),
                actual_mean=group.actual_traffic_index.mean(), prediction_mean=group.predicted_traffic_index.mean()))
    pd.DataFrame(bias).to_csv(run / "bias_by_actual_range.csv", index=False)
    write_json(run / "metrics.json", dict(folds=records, summary=json.loads(summary.reset_index().to_json(orient="records")),
        interpretation="Internal development estimates; residual=actual-predicted; descriptive fold SD; no independent significance claim"))
    return summary


def run_feature_experiment(experiment):
    run, rows, x = experiment["run"], experiment["cohort"], experiment["x"]
    folds, settings, device = experiment["folds"], experiment["settings"], experiment["device"]
    tables, selections, importances = [], [], []
    for fold in sorted(folds.fold.unique()):
        mask = folds.fold.to_numpy() == fold
        train, valid = rows.loc[~mask].copy(), rows.loc[mask].copy()
        directory = run / f"fold_{fold}"
        if set(train.split_group) & set(valid.split_group):
            raise ValueError("Outer geographic leakage")
        if verify_seal(directory):
            predictions = pd.read_csv(directory / "predictions.csv")
            selected = json.loads((directory / "selection.json").read_text())
            print(f"Reused completed fold {fold}", flush=True)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            selected, estimates = {}, {}
            train_x, valid_x = x.loc[train.city_id], x.loc[valid.city_id]
            for name, model in [("mean", DummyRegressor(strategy="mean")), ("median", DummyRegressor(strategy="median"))]:
                model.fit(train_x, train.traffic_index)
                estimates[name] = model.predict(valid_x)
                save_feature_model(directory / "models", name, model, experiment["extraction"], dict(city_ids=train.city_id.tolist()))
            for name in ("ridge", "extra_trees"):
                model, parameters = tune_estimator(name, train_x, train.traffic_index, train, settings, directory)
                estimates[name] = model.predict(valid_x)
                selected[name] = parameters
                save_feature_model(directory / "models", name, model, experiment["extraction"],
                                   dict(city_ids=train.city_id.tolist(), parameters=parameters))
                if name == "extra_trees" and settings["importance_repeats"]:
                    values = permutation_importance(model, valid_x, valid.traffic_index,
                        scoring="neg_mean_absolute_error", n_repeats=settings["importance_repeats"], random_state=settings["seed"], n_jobs=1)
                    pd.DataFrame(dict(feature=FEATURE_NAMES, importance_mean=values.importances_mean,
                                      importance_std=values.importances_std)).to_csv(directory / "tree_importance.csv", index=False)
            fit, stop = inner_split(train, settings["seed"] + int(fold), settings["inner_fraction"])
            inner = train[["city_id", "split_group"]].copy()
            inner["role"] = np.where(inner.city_id.isin(fit.city_id), "fit", "early_stop")
            inner.to_csv(directory / "mlp_inner_split.csv", index=False)
            _, history, epochs = train_mlp(x.loc[fit.city_id], fit.traffic_index, settings, device, settings["max_epochs"],
                                           (x.loc[stop.city_id], stop.traffic_index))
            history.to_csv(directory / "mlp_inner_history.csv", index=False)
            fitted, history, _ = train_mlp(train_x, train.traffic_index, settings, device, epochs)
            history.to_csv(directory / "mlp_refit_history.csv", index=False)
            estimates["mlp"] = predict_mlp(fitted, valid_x, device)
            selected["mlp_epochs"] = epochs
            save_feature_model(directory / "models", "mlp", fitted, experiment["extraction"],
                               dict(city_ids=train.city_id.tolist(), epochs=epochs))
            predictions = pd.concat([prediction_table(valid, estimates[name], name, int(fold)) for name in MODEL_NAMES], ignore_index=True)
            predictions.to_csv(directory / "predictions.csv", index=False)
            write_json(directory / "selection.json", selected)
            seal(directory)
            print(f"Finished fold {fold}: MLP MAE {metrics(valid.traffic_index, estimates['mlp'])['mae']:.2f}; {epochs} epochs", flush=True)
        check_predictions(predictions, valid, folds[mask], MODEL_NAMES)
        tables.append(predictions)
        selections.append(selected)
        if (directory / "tree_importance.csv").is_file():
            frame = pd.read_csv(directory / "tree_importance.csv")
            frame["fold"] = fold
            importances.append(frame)
    predictions = pd.concat(tables, ignore_index=True)
    check_predictions(predictions, rows, folds, MODEL_NAMES)
    if experiment["previous_predictions"] is not None:
        old = experiment["previous_predictions"].copy()
        old["model"] = "previous_gnn"
        check_predictions(old, rows, folds, ["previous_gnn"])
        predictions = pd.concat([predictions, old], ignore_index=True)
    summary = summarize_predictions(predictions, rows, run)
    write_json(run / "selected_hyperparameters.json", selections)
    if importances:
        pd.concat(importances).to_csv(run / "exploratory_tree_importance_by_fold.csv", index=False)
        pd.concat(importances).groupby("feature")["importance_mean"].agg(["mean", "std"]).sort_values("mean", ascending=False).to_csv(run / "exploratory_tree_importance.csv")
    final = run / "final"
    if not verify_seal(final):
        final.mkdir(parents=True, exist_ok=True)
        for name in ("mean", "median", "ridge", "extra_trees"):
            if name in {"mean", "median"}:
                model, parameters = DummyRegressor(strategy=name), {}
                model.fit(x, rows.traffic_index)
            else:
                # Mode of parameters selected INSIDE outer training folds; no outer scores used.
                counts = Counter(json.dumps(selection[name], sort_keys=True) for selection in selections)
                parameters = json.loads(sorted(counts, key=lambda key: (-counts[key], key))[0])
                model = estimator(name, settings["seed"]).set_params(**parameters).fit(x, rows.traffic_index)
            save_feature_model(final, name, model, experiment["extraction"], dict(city_ids=rows.city_id.tolist(), parameters=parameters))
        epochs = max(1, int(np.median([selection["mlp_epochs"] for selection in selections])))
        fitted, history, _ = train_mlp(x, rows.traffic_index, settings, device, epochs)
        history.to_csv(final / "mlp_history.csv", index=False)
        save_feature_model(final, "mlp", fitted, experiment["extraction"], dict(city_ids=rows.city_id.tolist(), epochs=epochs))
        write_json(final / "fit.json", dict(epochs=epochs, city_ids=rows.city_id.tolist(),
            rule="MLP median inner-selected epochs; conventional model parameters use mode of inner selections; no independent evaluation of final fitted-all models"))
        seal(final)
    diagnostic_plots(experiment, predictions, summary)
    write_regression_interpretation(summary, rows, run, "mlp")
    print(summary.round(3).to_string())
    print("These are internal development estimates. Read paired errors and all baselines; improvement is not assumed.")
    return summary, predictions


def diagnostic_plots(experiment, predictions, summary):
    import matplotlib.pyplot as plt
    plots = experiment["run"] / "plots"
    plots.mkdir(exist_ok=True)
    raw = experiment["raw_features"]
    names = ["physical_length_km", "junction_density_per_km2", "nearest_junction_mean_m", "circuity_mean", "sampled_betweenness_mean"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    values = [experiment["cohort"].traffic_index, *(raw[name] for name in names)]
    for ax, name, data in zip(axes.flat, ["Traffic Index", *names], values):
        ax.hist(data.dropna(), bins=20, color="steelblue")
        ax.set(xlabel=name, ylabel="Cities")
    fig.tight_layout()
    fig.savefig(plots / "distributions.png", dpi=150)
    plt.close(fig)
    models = summary.index.tolist()
    fig, axes = plt.subplots(2, len(models), figsize=(3.3 * len(models), 7), squeeze=False)
    for i, name in enumerate(models):
        part = predictions[predictions.model.eq(name)]
        axes[0, i].scatter(part.actual_traffic_index, part.predicted_traffic_index, s=12, alpha=.65)
        limits = [min(part.actual_traffic_index.min(), part.predicted_traffic_index.min()),
                  max(part.actual_traffic_index.max(), part.predicted_traffic_index.max())]
        axes[0, i].plot(limits, limits, "k--", linewidth=1)
        axes[0, i].set(title=name, xlabel="Actual Traffic Index", ylabel="OOF prediction")
        axes[1, i].scatter(part.predicted_traffic_index, part.residual, s=12, alpha=.65)
        axes[1, i].axhline(0, color="black", linestyle="--", linewidth=1)
        axes[1, i].set(xlabel="OOF prediction", ylabel="Actual - predicted")
    fig.tight_layout()
    fig.savefig(plots / "oof_diagnostics.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(summary.index, summary.mae_mean, yerr=summary.mae_std, capsize=4, color="steelblue")
    ax.set(ylabel="CV MAE (Traffic Index units)", title=f"Internal group CV: {len(experiment['cohort'])} cities; mean +/- fold SD")
    fig.tight_layout()
    fig.savefig(plots / "model_comparison.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for path in sorted(experiment["run"].glob("fold_*/mlp_inner_history.csv")):
        h = pd.read_csv(path)
        axes[0].plot(h.epoch, h.train_mae, label=path.parent.name)
        axes[1].plot(h.epoch, h.inner_validation_mae, label=path.parent.name)
    axes[0].set(title="Inner fit MAE", xlabel="Epoch", ylabel="Traffic Index units")
    axes[1].set(title="Inner stopping MAE", xlabel="Epoch", ylabel="Traffic Index units")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plots / "mlp_histories.png", dpi=150)
    plt.close(fig)
