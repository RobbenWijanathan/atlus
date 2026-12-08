"""Common-cohort group CV, persistent folds, and final graph-only models."""

import importlib.metadata
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import file_hash, fingerprint, write_json
from .graph_data import (GRAPH_FEATURES, GraphValidationError, align_manifest, cached_arrays, code_hash, schema)
from .prepare_data import PROJECT, load_prepared_dataset, split_conflicts

DEFAULTS = dict(seed=42, cv_folds=5, batch_size=2, max_epochs=100, patience=15,
                hidden=32, dropout=0.2, learning_rate=0.001, weight_decay=0.0001,
                ridge_alpha=100.0, inner_fraction=0.2)
MODELS = ("mean", "median", "graph_ridge", "gnn")


def package_versions():
    return {name: importlib.metadata.version(name) for name in
            ("numpy", "pandas", "networkx", "shapely", "pyproj", "scikit-learn", "torch", "torch-geometric", "matplotlib", "joblib")}


def source_info():
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(PROJECT), *args], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"
    return dict(commit=git("rev-parse", "HEAD"), dirty_status=git("status", "--porcelain"))


def experiment_code_hash():
    names = ["graph_data.py", "graph_model.py", "graph_experiment.py", "prepare_data.py"]
    return fingerprint(dict(conversion=code_hash(), **{
        name: Path(__file__).with_name(name).read_text(encoding="utf-8") for name in names}))


def lock_json(path, expected):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Incompatible/stale artifact: {path}; start a fresh run")
    else:
        write_json(path, expected)


def seal(directory):
    directory = Path(directory)
    files = {p.relative_to(directory).as_posix(): file_hash(p)
             for p in directory.rglob("*") if p.is_file() and p.name != "complete.json"}
    write_json(directory / "complete.json", files)


def verify_seal(directory):
    directory = Path(directory)
    path = directory / "complete.json"
    if not path.exists():
        return False
    files = json.loads(path.read_text())
    if not files or any(not (directory / name).is_file() or file_hash(directory / name) != digest
                        for name, digest in files.items()):
        raise ValueError(f"Modified/incomplete saved artifacts in {directory}; use a fresh run")
    return True


def make_folds(manifest, folds):
    folds = min(int(folds), manifest.split_group.nunique())
    if folds < 3:
        raise ValueError("Need at least three geographic groups/folds for outer CV and inner stopping")
    result = manifest[["city_id", "split_group"]].copy()
    result["fold"] = -1
    for fold, (_, valid) in enumerate(GroupKFold(folds).split(manifest, groups=manifest.split_group)):
        result.loc[valid, "fold"] = fold
    if result.groupby("split_group").fold.nunique().max() != 1 or (result.fold < 0).any():
        raise ValueError("Geographic groups cross folds")
    return result


def inner_split(train, seed, fraction):
    if train.split_group.nunique() < 2:
        raise ValueError("Need two training groups for group-disjoint early stopping")
    fit, stop = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
                    .split(train, groups=train.split_group))
    fit, stop = train.iloc[fit].copy(), train.iloc[stop].copy()
    if set(fit.split_group) & set(stop.split_group):
        raise ValueError("Inner geographic groups overlap")
    return fit, stop


def find_compatible_run(root, kind, manifest, settings):
    """Find the newest matching run by provenance, never by model performance."""
    columns = ["city_id", "graph_path", "graph_sha256", "traffic_index", "split_group"]
    expected = manifest[columns].sort_values("city_id").reset_index(drop=True)
    expected_folds = make_folds(expected, settings["cv_folds"])
    candidates = sorted((Path(root) / "outputs" / kind).glob("*/run.json"),
                        key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)
    for config_path in candidates:
        directory = config_path.parent
        try:
            config = json.loads(config_path.read_text())
            for table in (pd.DataFrame(config["manifest"]),
                          pd.read_csv(directory / "comparison_manifest.csv", keep_default_na=False)):
                actual = table[columns].sort_values("city_id").reset_index(drop=True)
                if not actual.equals(expected):
                    raise ValueError("Changed cohort, graphs, targets or groups")
            folds = pd.read_csv(directory / "folds.csv", keep_default_na=False)
            folds = folds[expected_folds.columns].sort_values("city_id").reset_index(drop=True)
            if not folds.equals(expected_folds):
                raise ValueError("Different outer folds")
            if any(config["settings"][key] != settings[key] for key in ("seed", "inner_fraction")):
                continue
            return directory
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def enforce_shared_protocol(experiment, expected_cities):
    """Require the full labeled cohort and persist identical folds for all notebooks."""
    root, run = experiment["root"], experiment["run"]
    manifest = align_manifest(root, pd.read_csv(root / "processed/city_manifest.csv", keep_default_na=False))
    rows, settings = experiment["cohort"], experiment["settings"]
    if len(manifest) != expected_cities:
        raise ValueError(f"Expected {expected_cities} labeled cities, found {len(manifest)}; copy the updated dataset folder.")
    actual = rows[manifest.columns].sort_values("city_id").reset_index(drop=True)
    if not actual.equals(manifest):
        raise ValueError("Full-cohort comparison requires every labeled city with unchanged targets/graphs/groups; inspect exclusions.csv.")
    folds = make_folds(manifest, settings["cv_folds"])
    actual_folds = experiment["folds"][folds.columns].sort_values("city_id").reset_index(drop=True)
    if not actual_folds.equals(folds) or folds.fold.nunique() != settings["cv_folds"]:
        raise ValueError("Outer folds differ from the shared full-cohort protocol; use matching settings and previous runs.")
    protocol = dict(version="full_cohort_group_cv_v1", manifest=manifest.to_dict("records"),
        folds=folds.to_dict("records"), seed=settings["seed"], inner_fraction=settings["inner_fraction"],
        sklearn=importlib.metadata.version("scikit-learn"),
        evaluation="Internal group CV; no untouched test set; all preprocessing/selection is training-only")
    directory = root / "outputs/comparison" / ("protocol_" + fingerprint(protocol)[:12])
    directory.mkdir(parents=True, exist_ok=True)
    lock_json(directory / "protocol.json", protocol)
    folds.to_csv(directory / "folds.csv", index=False)
    stopping = []
    for fold in sorted(folds.fold.unique()):
        train = manifest.loc[folds.fold.ne(fold)]
        fit, _ = inner_split(train, settings["seed"] + int(fold), settings["inner_fraction"])
        fit_ids = set(fit.city_id)
        stopping.extend(dict(city_id=row.city_id, split_group=row.split_group, outer_fold=int(fold),
                             role="fit" if row.city_id in fit_ids else "early_stop")
                        for row in train.itertuples())
    pd.DataFrame(stopping).to_csv(directory / "stopping_splits.csv", index=False)
    lock_json(run / "comparison_protocol.json", dict(protocol_id=directory.name, **protocol))
    print(f"Shared protocol: {len(rows)} cities, {rows.split_group.nunique()} groups, {folds.fold.nunique()} folds ({directory.name})")
    return directory


def write_regression_interpretation(summary, rows, run, neural):
    """Write conclusions only from this run's out-of-fold results."""
    ranked = summary.sort_values("mae_mean")
    best = ranked.index[0]
    lines = [f"Evaluated {len(rows)} cities in {rows.split_group.nunique()} geographic groups using internal group CV.",
             f"{best} has the lowest mean fold MAE: {ranked.iloc[0].mae_mean:.2f} Traffic Index units."]
    score = summary.loc[neural, "mae_mean"]
    for name in summary.index:
        if name != neural:
            other = summary.loc[name, "mae_mean"]
            relation = "lower than" if score < other else "higher than" if score > other else "equal to"
            lines.append(f"{neural} mean fold MAE ({score:.2f}) is {relation} {name} ({other:.2f}).")
    lines.extend(["MAE/RMSE are in original Traffic Index units; R² can be negative. Pooled OOF scores and mean fold scores use different weighting. Fold SD is descriptive; folds are not independent samples.",
        "These are new estimates for the expanded cohort. Older-cohort scores cannot establish improvement. Road crops and city-wide labels differ in coverage and dates; travel demand and public transport are unobserved. Final fitted-all models have no independent test score."])
    (Path(run) / "interpretation.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def metrics(actual, predicted):
    if not np.isfinite(predicted).all():
        raise ValueError("Nonfinite predictions")
    r2 = float(r2_score(actual, predicted)) if len(actual) >= 2 else float("nan")
    return dict(mae=float(mean_absolute_error(actual, predicted)),
                rmse=float(np.sqrt(mean_squared_error(actual, predicted))), r2=r2 if np.isfinite(r2) else None)


def prediction_table(rows, predictions, model, fold):
    if len(rows) != len(predictions):
        raise ValueError("Prediction/city alignment mismatch")
    table = rows[["city_id", "city", "country", "split_group"]].copy()
    table["model"], table["fold"] = model, fold
    table["actual_traffic_index"] = rows.traffic_index.to_numpy()
    table["predicted_traffic_index"] = predictions
    table["residual"] = table.actual_traffic_index - table.predicted_traffic_index
    table["absolute_error"] = table.residual.abs()
    return table


def graph_statistics(rows, cache):
    from .graph_model import read_arrays
    # Explicit schema only; no numeric columns are auto-selected from the manifest.
    return pd.DataFrame(np.stack([read_arrays(cache, city)["stats"] for city in rows.city_id]),
                        index=rows.city_id, columns=GRAPH_FEATURES)


def start_experiment(dataset_root, output_root=None, settings=None, resume=True, run_id=None, device=None):
    """Validate data and prepare caches/reports; no model training happens here."""
    import torch
    root = Path(dataset_root).resolve()
    output = Path(output_root or root / "outputs/graph_gnn").resolve()
    if not output.is_relative_to(root / "outputs" ):
        raise ValueError("OUTPUT_ROOT must be inside DATASET_ROOT/outputs")
    settings = {**DEFAULTS, **(settings or {})}
    if set(settings) != set(DEFAULTS):
        raise ValueError("Unknown experiment settings")
    for key in ("cv_folds", "batch_size", "max_epochs", "patience", "hidden"):
        if not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not (0 < settings["inner_fraction"] < 1 and 0 <= settings["dropout"] < 1
            and settings["learning_rate"] > 0 and settings["weight_decay"] >= 0 and settings["ridge_alpha"] > 0):
        raise ValueError("Invalid training settings")
    prepared = load_prepared_dataset(root)
    manifest = align_manifest(root, prepared)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = dict(settings=settings, manifest=manifest.to_dict("records"), source=source_info(),
                  prepared_metadata_sha256=file_hash(root / "processed/metadata.json"),
                  schema=schema(), implementation=experiment_code_hash(), packages=package_versions(), device=device)
    if run_id is None:
        run_id = "run_" + fingerprint(config)[:12] if resume else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:6]
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("RUN_ID must be a simple folder name")
    run = output / run_id
    if run.exists() and not resume:
        raise ValueError("Run already exists; choose a new RUN_ID or enable resume")
    if run.exists() and not (run / "run.json").is_file():
        raise ValueError("Unrecognized run directory; choose a fresh RUN_ID")
    run.mkdir(parents=True, exist_ok=True)
    lock_json(run / "run.json", config)
    write_json(run / "feature_schema.json", schema())
    write_json(run / "packages.json", config["packages"])
    kept, excluded = [], []
    duplicate_hashes = set(manifest.loc[manifest.graph_sha256.duplicated(keep=False), "graph_sha256"])
    for i, row in enumerate(manifest.to_dict("records"), 1):
        path = (root / row["graph_path"]).resolve()
        if not path.is_relative_to(root) or path.stem != row["city_id"]:
            raise ValueError("Unsafe or misaligned graph path")
        try:
            if row["graph_sha256"] in duplicate_hashes:
                raise GraphValidationError("Byte-identical graph assigned to multiple cities; review labels")
            arrays = cached_arrays(path, run / "cache", row["city_id"], row["graph_sha256"])
            row.update(nodes=len(arrays["x"]), directed_edges=arrays["edge_index"].shape[1])
            kept.append(row)
        except GraphValidationError as exc:
            excluded.append(dict(city_id=row["city_id"], graph_path=row["graph_path"], reason=str(exc)))
        if i % 25 == 0 or i == len(manifest):
            print(f"Validated/cached {i}/{len(manifest)} graphs", flush=True)
    pd.DataFrame(excluded, columns=["city_id", "graph_path", "reason"]).to_csv(run / "exclusions.csv", index=False)
    if not kept:
        raise ValueError(f"No valid graphs; inspect {run / 'exclusions.csv'}")
    cohort = pd.DataFrame(kept).reset_index(drop=True)
    folds = make_folds(cohort, settings["cv_folds"])
    lock_json(run / "cohort_and_folds.json", dict(cohort=cohort.to_dict("records"), folds=folds.to_dict("records")))
    cohort.to_csv(run / "comparison_manifest.csv", index=False)
    folds.to_csv(run / "folds.csv", index=False)
    historical = []
    candidates = [root / "processed/reports/original_splits.csv", *sorted((PROJECT / "outputs/archive").glob("**/splits.csv"))]
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        saved = pd.read_csv(path)
        try:
            conflicts = split_conflicts(prepared, saved)
            historical.append(dict(path=str(path), sha256=file_hash(path), status="checked",
                                   conflict_cities=len(conflicts)))
            conflicts.to_csv(run / f"historical_conflicts_{len(historical)}.csv", index=False)
        except (ValueError, KeyError) as exc:
            historical.append(dict(path=str(path), sha256=file_hash(path), status=str(exc)))
    write_json(run / "audit.json", dict(input_cities=len(manifest), retained_cities=len(cohort),
        retained_groups=int(cohort.split_group.nunique()), exclusions=len(excluded), historical_splits=historical,
        protocol="Internal group CV on the common graph cohort, including previously inspected cities; no untouched test claim",
        limitation="Approximate city-centre road crops and city-wide survey targets have different boundaries; reference dates may differ"))
    print(f"Run: {run}\n{len(cohort)} cities, {cohort.split_group.nunique()} groups, {folds.fold.nunique()} outer folds")
    return dict(root=root, run=run, cohort=cohort, folds=folds, settings=settings, device=device)


def run_experiment(experiment):
    from .graph_model import predict_rows, save_model, train_model
    run, rows, assignments = experiment["run"], experiment["cohort"], experiment["folds"]
    settings, device = experiment["settings"], experiment["device"]
    cache = run / "cache"
    x = graph_statistics(rows, cache)
    fold_tables, fold_metrics, epochs = [], [], []
    for fold in sorted(assignments.fold.unique()):
        directory = run / f"fold_{fold}"
        valid_mask = assignments.set_index("city_id").loc[rows.city_id, "fold"].to_numpy() == fold
        train, valid = rows.loc[~valid_mask].copy(), rows.loc[valid_mask].copy()
        if set(train.split_group) & set(valid.split_group):
            raise ValueError("Outer geographic leakage")
        if verify_seal(directory):
            predictions = pd.read_csv(directory / "predictions.csv")
            records = json.loads((directory / "metrics.json").read_text())
            chosen = json.loads((directory / "selection.json").read_text())["epochs"]
            print(f"Reused completed fold {fold}", flush=True)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            fit, stop = inner_split(train, settings["seed"] + int(fold), settings["inner_fraction"])
            inner = train[["city_id", "split_group"]].copy()
            inner["role"] = np.where(inner.city_id.isin(fit.city_id), "fit", "early_stop")
            inner.to_csv(directory / "inner_split.csv", index=False)
            _, _, history, chosen = train_model(fit, cache, settings, device, settings["max_epochs"], stop)
            pd.DataFrame(history).to_csv(directory / "inner_history.csv", index=False)
            write_json(directory / "selection.json", dict(epochs=chosen, architecture="fixed two-layer GraphSAGE",
                ridge_alpha=settings["ridge_alpha"], rule="Inner group validation MAE selects epoch only; fixed other hyperparameters"))
            gnn, normalizers, history, _ = train_model(train, cache, settings, device, chosen)
            pd.DataFrame(history).to_csv(directory / "refit_history.csv", index=False)
            save_model(gnn, normalizers, settings, directory / "gnn")
            estimates = {"gnn": predict_rows(gnn, valid, cache, normalizers, settings["batch_size"], device)}
            for name, estimator in [("mean", DummyRegressor(strategy="mean")),
                                    ("median", DummyRegressor(strategy="median")),
                                    ("graph_ridge", make_pipeline(StandardScaler(), Ridge(alpha=settings["ridge_alpha"])) )]:
                estimator.fit(x.loc[train.city_id], train.traffic_index)
                estimates[name] = estimator.predict(x.loc[valid.city_id])
                joblib.dump(estimator, directory / f"{name}.joblib")
            predictions = pd.concat([prediction_table(valid, estimates[name], name, int(fold)) for name in MODELS], ignore_index=True)
            predictions.to_csv(directory / "predictions.csv", index=False)
            records = [dict(model=name, fold=int(fold), cities=len(valid), groups=int(valid.split_group.nunique()),
                            **metrics(valid.traffic_index, estimates[name])) for name in MODELS]
            write_json(directory / "metrics.json", records)
            seal(directory)
            print(f"Finished fold {fold}: GNN MAE {records[-1]['mae']:.2f}; {chosen} epochs", flush=True)
        # Verify exact city/model/fold coverage even when resuming saved folds.
        for name in MODELS:
            part = predictions.loc[predictions.model.eq(name)]
            if (part.city_id.tolist() != valid.city_id.tolist() or not part.fold.eq(fold).all()
                    or not np.allclose(part.actual_traffic_index, valid.traffic_index)):
                raise ValueError("Saved predictions do not align with this cohort/fold")
        if len(predictions) != len(valid) * len(MODELS):
            raise ValueError("Unexpected saved prediction rows")
        fold_tables.append(predictions)
        fold_metrics.extend(records)
        epochs.append(chosen)
    predictions = pd.concat(fold_tables, ignore_index=True)
    scores = pd.DataFrame(fold_metrics)
    if predictions.duplicated(["city_id", "model"]).any() or any(
            set(predictions.loc[predictions.model.eq(name), "city_id"]) != set(rows.city_id) for name in MODELS):
        raise ValueError("Models do not share exactly the same OOF cohort")
    predictions.to_csv(run / "oof_predictions.csv", index=False)
    scores.to_csv(run / "fold_metrics.csv", index=False)
    summary = scores.groupby("model")[["mae", "rmse", "r2"]].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary["cities"], summary["groups"] = len(rows), rows.split_group.nunique()
    for name in MODELS:
        part = predictions[predictions.model.eq(name)]
        for key, value in metrics(part.actual_traffic_index, part.predicted_traffic_index).items():
            summary.loc[name, f"pooled_oof_{key}"] = value
    summary.to_csv(run / "model_comparison.csv")
    paired = scores.pivot(index="fold", columns="model", values="mae")
    for name in MODELS[:-1]:
        paired[f"gnn_minus_{name}"] = paired.gnn - paired[name]
    paired.to_csv(run / "paired_fold_mae.csv")
    predictions.sort_values("absolute_error", ascending=False).groupby("model", sort=False).head(10).to_csv(run / "largest_errors.csv", index=False)
    write_json(run / "metrics.json", dict(folds=fold_metrics, summary=json.loads(summary.reset_index().to_json(orient="records")),
        settings=settings, selected_epochs=epochs, final_epochs=max(1, int(np.median(epochs))),
        interpretation="Internal OOF estimates. Five fold scores are dependent. No independent confirmation or causal claim."))
    final = run / "final"
    if not verify_seal(final):
        final.mkdir(parents=True, exist_ok=True)
        chosen = max(1, int(np.median(epochs)))
        model, normalizers, history, _ = train_model(rows, cache, settings, device, chosen)
        save_model(model, normalizers, settings, final / "gnn")
        pd.DataFrame(history).to_csv(final / "history.csv", index=False)
        for name, estimator in [("mean", DummyRegressor(strategy="mean")), ("median", DummyRegressor(strategy="median")),
                                ("graph_ridge", make_pipeline(StandardScaler(), Ridge(alpha=settings["ridge_alpha"])) )]:
            estimator.fit(x, rows.traffic_index)
            joblib.dump(estimator, final / f"{name}.joblib")
        write_json(final / "fit.json", dict(city_ids=rows.city_id.tolist(), epochs=chosen,
            rule="Median inner-selected epochs, refit on all retained cities; this fit has no independent evaluation"))
        seal(final)
    diagnostic_plots(rows, predictions, summary, run)
    write_regression_interpretation(summary, rows, run, "gnn")
    print(summary.round(3).to_string())
    if any(summary.loc["gnn", "mae_mean"] >= summary.loc[name, "mae_mean"] for name in MODELS[:-1]):
        print("The GNN did not beat every baseline in internal CV. Learned topology has not demonstrated added value over any baseline it failed to beat.")
    else:
        print("The GNN has lower mean internal CV MAE than these baselines. Independent confirmation is still needed.")
    return summary, predictions


def diagnostic_plots(rows, predictions, summary, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = Path(run)
    plots = run / "plots"
    plots.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, field in zip(axes, ["traffic_index", "nodes", "directed_edges"]):
        ax.hist(rows[field], bins=20, color="steelblue")
        ax.set_title(field.replace("_", " "))
        ax.set_ylabel("Cities")
    fig.tight_layout()
    fig.savefig(plots / "data_distributions.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, len(MODELS), figsize=(15, 7))
    for column, name in enumerate(MODELS):
        part = predictions[predictions.model.eq(name)]
        axes[0, column].scatter(part.actual_traffic_index, part.predicted_traffic_index, s=12, alpha=0.65)
        limits = [min(part.actual_traffic_index.min(), part.predicted_traffic_index.min()),
                  max(part.actual_traffic_index.max(), part.predicted_traffic_index.max())]
        axes[0, column].plot(limits, limits, "k--", linewidth=1)
        axes[0, column].set(xlabel="Actual Traffic Index", ylabel="OOF prediction", title=name)
        axes[1, column].scatter(part.predicted_traffic_index, part.residual, s=12, alpha=0.65)
        axes[1, column].axhline(0, color="black", linestyle="--", linewidth=1)
        axes[1, column].set(xlabel="OOF prediction", ylabel="Actual - predicted")
    fig.tight_layout()
    fig.savefig(plots / "oof_diagnostics.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(summary.index, summary.mae_mean, yerr=summary.mae_std, capsize=4, color="steelblue")
    ax.set(ylabel="CV MAE (Traffic Index units)", title=f"Internal group CV: {len(rows)} cities; mean ± fold SD")
    fig.tight_layout()
    fig.savefig(plots / "model_comparison.png", dpi=150)
    plt.close(fig)
