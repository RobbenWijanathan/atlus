"""Second experiment: common cohort, geographic CV, locked artifacts, no test tuning."""

import argparse
import importlib.metadata
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .city_context import (NUMERIC_FEATURES, context_paths, load_context_tables,
                           match_context, numeric_inputs, plausibility_flags)
from .data import build_manifest, file_hash, fingerprint, manifest_fingerprint, write_json
from .evaluation import regression_metrics
from .features import cnn_config, extract_features, verify_feature_alignment
from .run import start_run
from .splits import validate_splits

IMAGE_FEATURES = [f"image_{i:03d}" for i in range(512)]
FEATURE_ORDER = IMAGE_FEATURES + NUMERIC_FEATURES
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0)
MODELS = ("mean", "median", "population", "numeric", "image", "combined")


def packages(names=("numpy", "pandas", "scikit-learn", "joblib", "Pillow", "shapely", "pyproj")):
    return {name: importlib.metadata.version(name) for name in names}


def lock_config(path, expected):
    """Never refresh a fingerprint to make incompatible artifacts look current."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Stale configuration/data: {path.name}. Start a fresh run; existing artifacts preserved.")
    else:
        write_json(path, expected)


def seal_files(directory, names, seal_name):
    out = Path(directory)
    lock_config(out / seal_name, {name: file_hash(out / name) for name in names})


def verify_seal(directory, seal_name):
    out = Path(directory)
    seal = out / seal_name
    if seal.exists():
        for name, digest in json.loads(seal.read_text()).items():
            if not (out / name).is_file() or file_hash(out / name) != digest:
                raise ValueError(f"Stale/modified artifact: {name}; start a fresh run")


def load_reference_splits(manifest, reference_dir):
    """Read the actual prior run; never reconstruct test membership from a seed."""
    ref = Path(reference_dir)
    required = ["manifest.csv", "splits.csv", "splits_metadata.json"]
    if any(not (ref / name).is_file() for name in required):
        raise FileNotFoundError(f"Set ORIGINAL_RUN_DIR to the historical run containing {required}; do not substitute a new random split")
    old = pd.read_csv(ref / "manifest.csv").fillna("")
    meta = json.loads((ref / "splits_metadata.json").read_text())
    if meta["sha256"] != file_hash(ref / "splits.csv") or meta["config"]["manifest"] != manifest_fingerprint(old):
        raise ValueError("Stale historical split/manifest metadata")
    assignments = validate_splits(old, pd.read_csv(ref / "splits.csv"), meta["config"]["cv_folds"])
    if set(manifest.city_id) != set(old.city_id):
        raise ValueError("Current image/target cohort differs from historical manifest; review a new evaluation design")
    keys = ["city_id", "traffic_index", "image_path", "image_sha256", "graph_sha256", "split_group"]
    current = manifest.set_index("city_id").sort_index()
    previous = old.set_index("city_id").sort_index()
    for key in keys[1:]:
        if key not in previous or not np.array_equal(current[key].to_numpy(), previous[key].to_numpy()):
            raise ValueError(f"Historical/current manifest mismatch in {key}; preserve benchmark and review inputs")
    return assignments.set_index("city_id").loc[manifest.city_id].reset_index()


def union_groups(manifest, matched):
    """Transitive union of existing metro groups and ALL validated GHSL matches."""
    parents = {city: city for city in manifest.city_id}
    def find(city):
        while parents[city] != city:
            parents[city] = parents[parents[city]]
            city = parents[city]
        return city
    def join(cities):
        cities = list(cities)
        for city in cities[1:]:
            a, b = find(cities[0]), find(city)
            parents[max(a, b)] = min(a, b)
    for _, part in manifest.groupby("split_group"):
        join(part.city_id)
    for _, part in matched.groupby("ghsl_urban_centre_id"):
        join(part.city_id)
    return {city: find(city) for city in parents}


def make_protocol(manifest, cohort, matched, original, cv_folds, out):
    if cv_folds < 2:
        raise ValueError("At least two CV folds required")
    out = Path(out)
    grouping = union_groups(manifest, matched)
    full = manifest[["city_id", "split_group"]].rename(columns={"split_group": "original_metro_group"})
    full = full.merge(original.rename(columns={"partition": "original_partition", "fold": "original_fold"}),
                      on="city_id", validate="one_to_one")
    full["split_group"] = full.city_id.map(grouping)
    mixed = full.groupby("split_group").original_partition.nunique()
    conflicts = set(mixed[mixed > 1].index)
    full["partition"] = full.original_partition
    # Keep every original test city out of development. Quarantine ALL members
    # of connected groups that bridge partitions, including unmatched bridges.
    full.loc[full.split_group.isin(conflicts), "partition"] = "quarantine"
    full["in_comparison_cohort"] = full.city_id.isin(cohort.city_id)
    full.to_csv(out / "all_group_assignments.csv", index=False)
    full[full.split_group.isin(conflicts)].to_csv(out / "split_conflicts.csv", index=False)
    assignments = full[full.in_comparison_cohort].set_index("city_id").loc[cohort.city_id].reset_index()
    assignments["fold"] = -1
    dev = assignments[assignments.partition == "development"]
    n_folds = min(cv_folds, dev.split_group.nunique())
    if n_folds < 2:
        raise ValueError("Too few independent development groups after quarantine")
    for fold, (_, valid) in enumerate(GroupKFold(n_folds).split(dev, groups=dev.split_group)):
        assignments.loc[dev.index[valid], "fold"] = fold
    if assignments[assignments.partition == "development"].groupby("fold").size().min() < 2:
        raise ValueError("Each validation fold needs at least two cities for R2")
    validate_protocol(assignments)
    assignments.to_csv(out / "context_splits.csv", index=False)
    protocol = dict(algorithm="original development only; transitive metro/GHSL groups; quarantine crossing groups; GroupKFold",
        requested_folds=cv_folds, actual_folds=n_folds, conflicts=len(conflicts),
        followup_allowed=not bool(conflicts), previously_inspected_test=True,
        counts=assignments.groupby("partition").agg(cities=("city_id", "size"), groups=("split_group", "nunique")).to_dict("index"),
        note="No original test city enters CV. CV folds are rebuilt for the complete-case cohort. Quarantined groups are excluded, never reassigned. New cities are needed for independent confirmation.")
    write_json(out / "protocol.json", protocol)
    return assignments, protocol


def validate_protocol(assignments):
    if assignments.city_id.duplicated().any():
        raise ValueError("Duplicate split city IDs")
    if not set(assignments.partition) <= {"development", "test", "quarantine"}:
        raise ValueError("Invalid partition")
    if assignments.groupby("split_group").partition.nunique().max() > 1:
        raise ValueError("Geographic group crosses partitions")
    dev = assignments[assignments.partition == "development"]
    if dev.groupby("split_group").fold.nunique().max() > 1:
        raise ValueError("Geographic group crosses CV folds")
    if len(set(dev.fold)) < 2 or (dev.fold < 0).any():
        raise ValueError("Invalid development folds")
    if "original_partition" in assignments and (dev.original_partition != "development").any():
        raise ValueError("Original test city entered development")


def prepare_experiment(dataset_root, repo_dir, out, original_run_dir, cv_folds=5):
    root, repo, out = map(Path, (dataset_root, repo_dir, out))
    out.mkdir(parents=True, exist_ok=True)
    verify_seal(out, "preparation_seal.json")
    manifest, audit = build_manifest(root, repo / "configs", out / "image_audit")
    original = load_reference_splits(manifest, original_run_dir)
    input_files = context_paths(root)
    input_files["overrides"] = repo / "configs/ghsl_overrides.csv"
    input_files["requirements"] = repo / "requirements-context.txt"
    input_files["base_requirements"] = repo / "requirements-colab.txt"
    for name in ["manifest.csv", "splits.csv", "splits_metadata.json"]:
        input_files["original_" + name] = Path(original_run_dir) / name
    lock_config(out / "input_fingerprints.json", dict(manifest=manifest_fingerprint(manifest),
        files={name: file_hash(path) for name, path in input_files.items()}, cv_folds=cv_folds,
        source={p.name: file_hash(p) for p in sorted((repo / "src/atlus").glob("*.py"))},
        configs={p.name: file_hash(p) for p in sorted((repo / "configs").glob("*.csv"))}, packages=packages()))
    if (out / "preparation_seal.json").exists():
        cohort = pd.read_csv(out / "comparison_manifest.csv", dtype={"ghsl_urban_centre_id": str}, float_precision="round_trip").fillna("")
        return manifest, cohort, pd.read_csv(out / "context_splits.csv"), json.loads((out / "protocol.json").read_text())
    table, paths = load_context_tables(root, out)
    cohort, matched = match_context(manifest, audit, table, paths, input_files["overrides"], out)
    assignments, protocol = make_protocol(manifest, cohort, matched, original, cv_folds, out)
    # Use evaluation groups everywhere in model reports; retain original metro IDs.
    cohort = cohort.rename(columns={"split_group": "original_metro_group"})
    cohort["split_group"] = assignments.split_group.to_numpy()
    cohort.to_csv(out / "comparison_manifest.csv", index=False)
    original.to_csv(out / "original_splits_snapshot.csv", index=False)
    for name in ["city_overrides.csv", "metro_groups.csv"]:
        shutil.copyfile(repo / "configs" / name, out / ("snapshot_" + name))
    protocol_excluded = assignments[assignments.partition == "quarantine"][["city_id"]].copy()
    protocol_excluded["reason"] = "geographic component crosses historical development/test boundary"
    protocol_excluded.to_csv(out / "protocol_exclusions.csv", index=False)
    seal_files(out, [p.name for p in out.iterdir() if p.suffix in {".csv", ".json"} and p.name not in {"run.json"}], "preparation_seal.json")
    # The same canonical CSV read on first use and resume prevents type drift
    # in source audit columns (e.g. textual GHSL IDs or raw numeric strings).
    cohort = pd.read_csv(out / "comparison_manifest.csv", dtype={"ghsl_urban_centre_id": str}, float_precision="round_trip").fillna("")
    return manifest, cohort, assignments, protocol


def load_validated_image_cache(manifest, source_dir, image_size):
    """Validate full cache provenance first, then select rows strictly by city ID."""
    source = Path(source_dir)
    config = json.loads((source / "features_metadata.json").read_text())
    expected_cnn = cnn_config(image_size)
    saved_manifest = pd.read_csv(source / "manifest.csv").fillna("")
    if config["config"]["manifest"] != manifest_fingerprint(saved_manifest):
        raise ValueError("Stale cache source manifest")
    if config["config"]["cnn"] != expected_cnn or json.loads((source / "cnn_config.json").read_text()) != expected_cnn:
        raise ValueError("Stale cache preprocessing/weights identity")
    if config["config"]["versions"] != packages(("torch", "torchvision", "Pillow", "numpy")):
        raise ValueError("Cache package versions differ; set IMAGE_CACHE_DIR=None for fresh extraction")
    for name, digest in config["config"]["implementation"].items():
        if file_hash(Path(__file__).with_name(name)) != digest:
            raise ValueError("Cache implementation differs; set IMAGE_CACHE_DIR=None for fresh extraction")
    if set(config["config"]["implementation"]) != {"features.py", "preprocessing.py"}:
        raise ValueError("Missing cache implementation provenance")
    for name, key in [("features.npz", "cache_sha256"), ("cnn_state.pt", "state_sha256")]:
        if file_hash(source / name) != config[key]:
            raise ValueError(f"Stale cache content: {name}")
    with np.load(source / "features.npz", allow_pickle=False) as cache:
        features, ids = cache["features"], cache["city_ids"].tolist()
    verify_feature_alignment(saved_manifest, ids, features)
    old = saved_manifest.set_index("city_id")
    for row in manifest.itertuples():
        if row.city_id not in old.index or old.loc[row.city_id, "image_sha256"] != row.image_sha256:
            raise ValueError(f"Cache image content mismatch: {row.city_id}")
    return features[[ids.index(city) for city in manifest.city_id]]


def context_image_features(manifest, dataset_root, out, image_size=224, batch_size=16, cache_dir=None):
    out, root = Path(out), Path(dataset_root)
    verify_seal(out, "encoder_seal.json")
    for row in manifest.itertuples():
        if file_hash(root / row.image_path) != row.image_sha256:
            raise ValueError(f"Image changed after audit: {row.city_id}")
    source = Path(cache_dir) if cache_dir else out / "encoder"
    lock_config(out / "feature_request.json", dict(city_ids=manifest.city_id.tolist(),
        images=manifest.image_sha256.tolist(), cnn=cnn_config(image_size), batch_size=batch_size,
        source=str(source.resolve()), packages=packages(("torch", "torchvision", "Pillow", "numpy"))))
    if cache_dir:
        features = load_validated_image_cache(manifest, source, image_size)
    else:
        features = extract_features(manifest, root, source, image_size, batch_size)
        # The shared extractor's manifest is needed for future validated reuse.
        manifest.to_csv(source / "manifest.csv", index=False)
    for name in ["cnn_config.json", "cnn_state.pt"]:
        target = out / name
        if target.exists() and file_hash(target) != file_hash(source / name):
            raise ValueError(f"Existing encoder artifact mismatch: {name}")
        if not target.exists():
            shutil.copyfile(source / name, target)
    feature_file = out / "image_features.npz"
    if feature_file.exists():
        with np.load(feature_file, allow_pickle=False) as cached:
            verify_feature_alignment(manifest, cached["city_ids"], cached["features"])
            if not np.array_equal(features, cached["features"]):
                raise ValueError("Run image features differ from validated source")
    else:
        np.savez_compressed(feature_file, features=features, city_ids=manifest.city_id.to_numpy(dtype=str))
    write_json(out / "image_cache_provenance.json", dict(source=str(source.resolve()),
        source_metadata=json.loads((source / "features_metadata.json").read_text()),
        ordered_city_ids=manifest.city_id.tolist(), image_hashes=manifest.image_sha256.tolist()))
    write_json(out / "inference_encoder.json", dict(packages=packages(("torch", "torchvision", "Pillow", "numpy")),
        implementation={name: file_hash(Path(__file__).with_name(name)) for name in ["features.py", "preprocessing.py"]}))
    seal_files(out, ["cnn_config.json", "cnn_state.pt", "image_features.npz", "image_cache_provenance.json", "inference_encoder.json"], "encoder_seal.json")
    return pd.DataFrame(features, index=pd.Index(manifest.city_id, name="city_id"), columns=IMAGE_FEATURES)


def feature_matrix(cohort, image_features):
    """Only explicit predictor names enter X; no target/identity columns allowed."""
    if list(image_features.columns) != IMAGE_FEATURES or image_features.index.has_duplicates:
        raise ValueError("Unexpected CNN feature schema or duplicate city IDs")
    if cohort.city_id.duplicated().any() or not set(cohort.city_id) <= set(image_features.index):
        raise ValueError("Image/context city IDs do not align")
    numeric = cohort.set_index("city_id")[NUMERIC_FEATURES].astype(float)
    if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any():
        raise ValueError("Missing/invalid numeric features")
    if (numeric.iloc[:, :2] <= 0).any().any():
        raise ValueError("Population and population density must be positive")
    matrix = pd.concat([image_features.loc[cohort.city_id], numeric.loc[cohort.city_id]], axis=1)
    if list(matrix.columns) != FEATURE_ORDER or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Invalid feature ordering or values")
    return matrix


def make_estimator(name, alpha=1.0):
    if name in {"mean", "median"}:
        return DummyRegressor(strategy=name)
    blocks = []
    if name in {"image", "combined"}:
        blocks.append(("image", StandardScaler(), IMAGE_FEATURES))
    if name in {"numeric", "combined", "population"}:
        numeric = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
        blocks.append(("numeric", numeric, ["population"] if name == "population" else NUMERIC_FEATURES))
    if not blocks:
        raise ValueError(f"Unknown model {name}")
    return Pipeline([("features", ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)),
                     ("ridge", Ridge(alpha=alpha, solver="svd"))])


def aligned_data(cohort, assignments, matrix):
    if set(cohort.city_id) != set(assignments.city_id) or list(matrix.index) != cohort.city_id.tolist():
        raise ValueError("Context, splits, labels and features must align by city ID")
    assignments = assignments.set_index("city_id").loc[cohort.city_id].reset_index()
    validate_protocol(assignments)
    if assignments.split_group.tolist() != cohort.split_group.tolist():
        raise ValueError("Comparison manifest and split groups differ")
    if list(matrix.columns) != FEATURE_ORDER:
        raise ValueError("Feature allowlist violation")
    return assignments


def prediction_rows(cohort, predicted, model, fold):
    table = cohort[["city_id", "city", "country", "ghsl_urban_centre_id", "split_group"]].copy()
    table["model"], table["fold"] = model, fold
    table["actual_traffic_index"] = cohort.traffic_index.to_numpy(dtype=float)
    table["predicted_traffic_index"] = np.asarray(predicted, dtype=float)
    table["residual"] = table.actual_traffic_index - table.predicted_traffic_index
    table["absolute_error"] = table.residual.abs()
    return table


def fit_context_models(cohort, assignments, matrix, out, alphas=ALPHAS):
    """Selected-CV OOF estimates, not nested/unbiased confirmation estimates."""
    out = Path(out)
    assignments = aligned_data(cohort, assignments, matrix)
    if not len(alphas) or any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("Ridge alphas must be finite and positive")
    verify_seal(out, "model_seal.json")
    config = dict(cohort=manifest_fingerprint(cohort), splits=fingerprint(assignments.to_dict("records")),
        matrix=fingerprint({"ids": matrix.index.tolist(), "values": matrix.to_numpy().tolist()}),
        feature_order=FEATURE_ORDER, alphas=list(alphas), packages=packages(),
        implementation=file_hash(Path(__file__)))
    lock_config(out / "fit_config.json", config)
    if (out / "model_seal.json").exists():
        return json.loads((out / "metrics.json").read_text())
    dev = assignments.partition.to_numpy() == "development"
    x, y = matrix.loc[dev], cohort.loc[dev, "traffic_index"].to_numpy(dtype=float)
    dev_cohort = cohort.loc[dev].reset_index(drop=True)
    dev_splits = assignments.loc[dev].reset_index(drop=True)
    fold_numbers = dev_splits.fold.to_numpy()
    folds = [(np.flatnonzero(fold_numbers != f), np.flatnonzero(fold_numbers == f)) for f in sorted(set(fold_numbers))]
    rows, selected_oof, choices = [], [], {}
    for name in MODELS:
        trials = [None] if name in {"mean", "median"} else alphas
        candidates = []
        for alpha in trials:
            scores, predictions = [], np.empty(len(y), dtype=float)
            estimator = make_estimator(name, alpha)
            for fold, (train, valid) in enumerate(folds):
                if set(dev_splits.iloc[train].split_group) & set(dev_splits.iloc[valid].split_group):
                    raise ValueError("Group leakage in CV")
                fitted = clone(estimator).fit(x.iloc[train], y[train])
                predicted = fitted.predict(x.iloc[valid])
                predictions[valid] = predicted
                score = dict(model=name, alpha=alpha, fold=fold,
                    train_cities=len(train), validation_cities=len(valid),
                    train_groups=dev_splits.iloc[train].split_group.nunique(),
                    validation_groups=dev_splits.iloc[valid].split_group.nunique(),
                    **regression_metrics(y[valid], predicted))
                rows.append(score)
                scores.append(score["mae"])
            candidates.append((float(np.mean(scores)), alpha, predictions))
        # Fixed grid order breaks exact ties, never test scores.
        _, alpha, predictions = min(candidates, key=lambda trial: trial[0])
        choices[name] = alpha
        selected_oof.append(prediction_rows(dev_cohort, predictions, name, fold_numbers))
        fitted = make_estimator(name, alpha).fit(x, y)
        joblib.dump(fitted, out / f"{name}.joblib")
    results = pd.DataFrame(rows)
    results.to_csv(out / "cv_results.csv", index=False)
    selected = pd.concat([results[(results.model == name) & (results.alpha.isna() if alpha is None else results.alpha == alpha)] for name, alpha in choices.items()])
    selected.to_csv(out / "selected_fold_results.csv", index=False)
    summary = selected.groupby("model").agg(mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"), r2_mean=("r2", "mean"), r2_std=("r2", "std"))
    summary["cities"], summary["groups"] = len(y), dev_splits.split_group.nunique()
    summary["selected_alpha"] = pd.Series(choices)
    summary.to_csv(out / "model_comparison.csv")
    oof = pd.concat(selected_oof, ignore_index=True)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    oof.sort_values("absolute_error", ascending=False).groupby("model").head(10).to_csv(out / "largest_development_errors.csv", index=False)
    pivot = selected.pivot(index="fold", columns="model", values="mae")
    paired = pd.DataFrame({f"combined_minus_{name}": pivot.combined - pivot[name] for name in ["mean", "median", "image", "numeric"]})
    paired.to_csv(out / "paired_mae_differences.csv")
    best = summary.mae_mean.idxmin()
    image_value = summary.loc["combined", "mae_mean"] < summary.loc["numeric", "mae_mean"]
    metrics = dict(selection_metric="development group-CV MAE", selected_alphas=choices,
        development_cv=summary.drop(columns="selected_alpha").to_dict("index"),
        selected_model=best, image_added_value=("Combined has lower selected CV MAE; independent confirmation needed" if image_value else "Image has not demonstrated additional predictive value over numeric-only"),
        residual="actual - predicted", std="sample SD across folds, ddof=1",
        estimate_warning="Selected CV scores/OOF plots are model-selection estimates. Folds are not independent significance replicates. No test results used.",
        baseline_constants={name: float(joblib.load(out / f"{name}.joblib").constant_.item()) for name in ["mean", "median"]})
    write_json(out / "metrics.json", metrics)
    write_json(out / "numeric_schema.json", dict(feature_order=FEATURE_ORDER,
        numeric_features=NUMERIC_FEATURES, units=["people", "people/km2", "km/km2"],
        transform="log1p numeric only, then training-fold StandardScaler per block; Ridge",
        population_density="population / urban_area_km2", road_density_conversion="GHSL m/m2 * 1000",
        reference_years={"population": 2025, "area": 2025, "roads": 2024}))
    names = [f"{name}.joblib" for name in MODELS] + ["fit_config.json", "metrics.json", "numeric_schema.json", "cv_results.csv", "selected_fold_results.csv", "model_comparison.csv", "oof_predictions.csv", "paired_mae_differences.csv", "largest_development_errors.csv"]
    seal_files(out, names, "model_seal.json")
    return metrics


def plot_numeric_distributions(cohort, assignments, out):
    import matplotlib.pyplot as plt
    out = Path(out)
    dev_ids = set(assignments.loc[assignments.partition == "development", "city_id"])
    dev = cohort[cohort.city_id.isin(dev_ids)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, feature in zip(axes, NUMERIC_FEATURES):
        ax.hist(np.log1p(dev[feature].astype(float)), bins=16, edgecolor="white")
        ax.set(xlabel=f"log1p({feature})", ylabel="Development cities")
    fig.tight_layout(); fig.savefig(out / "numeric_distributions.png", dpi=150); plt.close(fig)


def plot_context_results(cohort, assignments, out):
    import matplotlib.pyplot as plt
    out = Path(out)
    plot_numeric_distributions(cohort, assignments, out)
    oof = pd.read_csv(out / "oof_predictions.csv")
    for name, part in oof.groupby("model"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        actual, predicted = part.actual_traffic_index, part.predicted_traffic_index
        low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        axes[0].scatter(actual, predicted, alpha=.7)
        axes[0].plot([low, high], [low, high], "k--")
        axes[0].set(xlabel="Actual Traffic Index", ylabel="Predicted Traffic Index", title=f"{name}: development OOF")
        axes[1].scatter(predicted, part.residual, alpha=.7)
        axes[1].axhline(0, color="black", linestyle="--")
        axes[1].set(xlabel="Predicted Traffic Index", ylabel="Residual (actual - predicted)", title="Selected-CV estimate")
        fig.tight_layout(); fig.savefig(out / f"oof_{name}.png", dpi=150); plt.close(fig)
    summary = pd.read_csv(out / "model_comparison.csv").sort_values("mae_mean")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(summary.model, summary.mae_mean, xerr=summary.mae_std)
    ax.set(xlabel="Development CV MAE (error bars: fold SD)", title="Same cities and folds for every model")
    fig.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=150); plt.close(fig)


def followup_test(cohort, assignments, matrix, out, enabled=False):
    """Optional once-only benchmark on previously inspected cities, never tuning."""
    if not enabled:
        return {"status": "disabled; no follow-up test predictions made"}
    out = Path(out)
    protocol = json.loads((out / "protocol.json").read_text())
    if not protocol["followup_allowed"]:
        raise ValueError("Historical split has geographic conflicts; follow-up benchmark disabled")
    if not (out / "model_seal.json").exists():
        raise ValueError("Freeze model choices before follow-up evaluation")
    verify_seal(out, "model_seal.json")
    verify_seal(out, "followup_seal.json")
    assignments = aligned_data(cohort, assignments, matrix)
    locked = json.loads((out / "fit_config.json").read_text())
    if locked["cohort"] != manifest_fingerprint(cohort) or locked["splits"] != fingerprint(assignments.to_dict("records")) or locked["matrix"] != fingerprint({"ids": matrix.index.tolist(), "values": matrix.to_numpy().tolist()}):
        raise ValueError("Follow-up inputs differ from locked model selection")
    if (out / "followup_seal.json").exists():
        return json.loads((out / "followup_metrics.json").read_text())
    test = assignments.partition.to_numpy() == "test"
    if test.sum() < 2:
        raise ValueError("Too few test cities in comparison cohort")
    result = {"label": "Follow-up benchmark on a previously inspected test set", "cities": int(test.sum()), "models": {}}
    tables = []
    for name in MODELS:
        prediction = joblib.load(out / f"{name}.joblib").predict(matrix.loc[test])
        part = prediction_rows(cohort.loc[test], prediction, name, -1)
        tables.append(part)
        result["models"][name] = regression_metrics(part.actual_traffic_index, prediction)
    predictions = pd.concat(tables, ignore_index=True)
    predictions.to_csv(out / "followup_predictions.csv", index=False)
    predictions.sort_values("absolute_error", ascending=False).groupby("model").head(10).to_csv(out / "largest_followup_errors.csv", index=False)
    write_json(out / "followup_metrics.json", result)
    seal_files(out, ["followup_metrics.json", "followup_predictions.csv", "largest_followup_errors.csv"], "followup_seal.json")
    return result


def predict_traffic_index_with_context(image_path, population, urban_area_km2,
                                     road_density_km_per_km2, model_dir):
    """Requires image + compatible urban-centre statistics; no dataset lookup."""
    import torch
    from .features import load_encoder
    from .preprocessing import image_tensor
    values = numeric_inputs(population, urban_area_km2, road_density_km_per_km2)
    flags = plausibility_flags(values, float(urban_area_km2))
    if flags:
        raise ValueError("Numeric inputs require review: " + "; ".join(flags))
    out = Path(model_dir)
    for name in ["model_seal.json", "encoder_seal.json", "cnn_config.json", "cnn_state.pt", "numeric_schema.json", "combined.joblib", "fit_config.json", "inference_encoder.json"]:
        if not (out / name).is_file():
            raise FileNotFoundError(f"Incomplete context model: missing {name}")
    # Only inference assets are read; training CSV/feature caches are unnecessary.
    for seal, names in [("encoder_seal.json", ["cnn_config.json", "cnn_state.pt"]),
                        ("model_seal.json", ["combined.joblib", "numeric_schema.json", "fit_config.json"])]:
        hashes = json.loads((out / seal).read_text())
        for name in names:
            if hashes.get(name) != file_hash(out / name):
                raise ValueError(f"Stale/modified inference artifact: {name}")
    config = json.loads((out / "cnn_config.json").read_text())
    if config != cnn_config(config["preprocessing"]["image_size"]):
        raise ValueError("Unsupported saved CNN configuration")
    schema = json.loads((out / "numeric_schema.json").read_text())
    if schema["feature_order"] != FEATURE_ORDER or schema["numeric_features"] != NUMERIC_FEATURES:
        raise ValueError("Unsupported saved numeric schema")
    fitted_config = json.loads((out / "fit_config.json").read_text())
    if fitted_config["implementation"] != file_hash(Path(__file__)):
        raise ValueError("Reload the experiment source version recorded in run artifacts")
    encoder_seal = json.loads((out / "encoder_seal.json").read_text())
    if file_hash(out / "inference_encoder.json") != encoder_seal.get("inference_encoder.json"):
        raise ValueError("Modified encoder provenance")
    encoder_meta = json.loads((out / "inference_encoder.json").read_text())
    if encoder_meta["packages"] != packages(("torch", "torchvision", "Pillow", "numpy")):
        raise ValueError("Reload with the recorded encoder package versions")
    if set(encoder_meta["implementation"]) != {"features.py", "preprocessing.py"}:
        raise ValueError("Missing encoder implementation provenance")
    for name, digest in encoder_meta["implementation"].items():
        if file_hash(Path(__file__).with_name(name)) != digest:
            raise ValueError("Encoder implementation changed; reload the recorded source")
    for name in ["numpy", "scikit-learn", "joblib"]:
        if fitted_config["packages"][name] != importlib.metadata.version(name):
            raise ValueError(f"Reload with recorded {name} version from run artifacts")
    encoder, device = load_encoder(out / "cnn_state.pt")
    tensor = image_tensor(image_path, config["preprocessing"]).unsqueeze(0).to(device)
    with torch.inference_mode():
        image_features = encoder(tensor).cpu().numpy()
    matrix = pd.DataFrame(np.concatenate([image_features, values[None, :]], axis=1), columns=FEATURE_ORDER)
    return float(joblib.load(out / "combined.joblib").predict(matrix)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--original-run-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/context"))
    parser.add_argument("--resume-run", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    settings = dict(experiment="city_context", random_seed=42, image_size=224, batch_size=16, cv_folds=5,
                    original_run_dir=str(args.original_run_dir.resolve()), cache_dir=str(args.cache_dir) if args.cache_dir else None)
    out = start_run(args.output_root, settings, repo, args.resume_run)
    manifest, cohort, assignments, protocol = prepare_experiment(args.dataset_root, repo, out, args.original_run_dir)
    print("Run:", out); print(json.dumps(protocol, indent=2))
    if args.audit_only:
        return
    from .run import seed_runtime
    from .evaluation import development_plots
    from .preprocessing import preprocessing_config
    seed_runtime(42)
    development_plots(cohort, assignments[["city_id", "partition", "fold"]], args.dataset_root, out, preprocessing_config())
    images = context_image_features(manifest, args.dataset_root, out, cache_dir=args.cache_dir)
    print(json.dumps(fit_context_models(cohort, assignments, feature_matrix(cohort, images), out), indent=2))
    plot_context_results(cohort, assignments, out)


if __name__ == "__main__":
    main()
