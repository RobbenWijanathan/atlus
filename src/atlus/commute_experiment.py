"""Two targets, common geographic folds, and a fixed size-versus-structure comparison."""

import json
import platform
import shutil
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, GroupKFold

from .commute_models import (COMPARISONS, FEATURE_SETS, TARGETS, SubsetPreprocessor,
                             save_commute_model, subset)
from .data import city_identity, file_hash, fingerprint, write_json
from .feature_experiment import (DEFAULTS, RIDGE_GRID, TREE_GRID, estimator, feature_quality,
                                 packages, validate_folds)
from .feature_models import predict_mlp, train_mlp
from .graph_data import GraphValidationError, align_manifest
from .graph_experiment import (enforce_shared_protocol, inner_split, lock_json, make_folds,
                               seal, source_info, verify_seal)
from .graph_statistics import cached_features, extraction_code_hash, feature_matrix, feature_schema
from .prepare_data import load_prepared_dataset


def load_targets(root, manifest):
    """Align both labels by ID; never replace or rename the original traffic target."""
    labels = pd.read_csv(Path(root) / "numbeo_traffic_index.csv", keep_default_na=False)
    labels["city_id"] = labels.City.map(city_identity)
    if labels.city_id.duplicated().any() or set(labels.city_id) != set(manifest.city_id):
        raise ValueError("Numbeo must have exactly one matching row per prepared city ID")
    aligned = labels.set_index("city_id").loc[manifest.city_id]
    rows = manifest.copy()
    for target, definition in TARGETS.items():
        values = pd.to_numeric(aligned[definition["column"]], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Missing/nonfinite/nonpositive {target} labels")
        if target == "traffic_index" and not np.array_equal(values, manifest.traffic_index.to_numpy()):
            raise ValueError("Numbeo Traffic Index disagrees with the prepared/source labels")
        rows[target] = values
    return rows


def code_hash():
    names = ("commute_experiment.py", "commute_models.py", "commute_reports.py", "feature_models.py",
             "feature_experiment.py", "graph_experiment.py", "graph_data.py", "prepare_data.py", "data.py")
    return fingerprint(dict(extraction=extraction_code_hash(), **{
        name: Path(__file__).with_name(name).read_text(encoding="utf-8") for name in names}))


def cache_sources(root, current, requested):
    if requested == "auto":
        directories = [p for pattern in ("graph_features/*/cache", "graph_ordinal/*/preparation/cache",
                                         "commute_structure/*/preparation/cache")
                       for p in (root / "outputs").glob(pattern)]
    else:
        directories = [Path(p).resolve() for p in (requested or [])]
    return sorted({p for p in directories if p.is_dir() and p.resolve() != current.resolve()}, key=str)


def prepare_features(root, rows, prep, extraction, requested):
    cache = prep / "cache"
    sources = cache_sources(root, cache, requested)
    raw, audits, provenance, exclusions = [], [], [], []
    repeated = set(rows.loc[rows.graph_sha256.duplicated(keep=False), "graph_sha256"])
    for i, row in enumerate(rows.itertuples(), 1):
        path = (root / row.graph_path).resolve()
        decision = dict(city_id=row.city_id, status="current_cache_or_extracted", rejections=[])
        try:
            if not path.is_relative_to(root) or path.stem != row.city_id or not path.is_file():
                raise GraphValidationError("Missing/unsafe/misaligned GraphML path")
            if row.graph_sha256 in repeated:
                raise GraphValidationError("Byte-identical graphs assigned to different cities")
            result = None
            if not (cache / f"{row.city_id}.json").exists():
                for old in sources:
                    files = [old / f"{row.city_id}.json", old / f"{row.city_id}.meta.json"]
                    if not all(p.is_file() for p in files):
                        continue  # Never ask the cache helper to write an old directory.
                    try:
                        result = cached_features(path, old, row.city_id, row.graph_sha256, **extraction)
                    except (ValueError, KeyError, OSError, TypeError) as exc:
                        decision["rejections"].append(dict(source=str(old), reason=str(exc)))
                        continue
                    cache.mkdir(parents=True, exist_ok=True)
                    for source in files:
                        shutil.copyfile(source, cache / source.name)
                    decision.update(status="reused_verified_cache", source=str(old),
                                    sha256={p.name: file_hash(p) for p in files})
                    break
            if result is None:
                result = cached_features(path, cache, row.city_id, row.graph_sha256, **extraction)
            features, audit = result
            if list(features) != list(FEATURE_SETS["full"]):
                raise ValueError("Cached feature order differs from the declared schema")
            raw.append(dict(city_id=row.city_id, **features))
            audits.append(dict(city_id=row.city_id, **audit))
            provenance.append(decision)
        except (GraphValidationError, OSError, ET.ParseError) as exc:
            exclusions.append(dict(city_id=row.city_id, graph_path=row.graph_path, reason=str(exc)))
        if i % 10 == 0 or i == len(rows):
            print(f"Prepared graph features {i}/{len(rows)}", flush=True)
    pd.DataFrame(exclusions, columns=["city_id", "graph_path", "reason"]).to_csv(prep / "exclusions.csv", index=False)
    write_json(prep / "cache_provenance.json", provenance)
    if exclusions:
        raise ValueError(f"Full-cohort comparison stopped; inspect {prep / 'exclusions.csv'}")
    write_json(prep / "graph_audits.json", audits)
    return pd.DataFrame(raw)


def start_commute_experiment(dataset_root, output_root=None, settings=None, resume=True, run_id=None,
                             device=None, expected_cities=342, expected_groups=334, previous_caches="auto"):
    """Validate and prepare data only. No estimators are fitted here."""
    root = Path(dataset_root).resolve()
    output = Path(output_root or root / "outputs/commute_structure").resolve()
    if output != root / "outputs/commute_structure":
        raise ValueError("OUTPUT_ROOT must be DATASET_ROOT/outputs/commute_structure")
    settings = {**DEFAULTS, **(settings or {})}
    if set(settings) != set(DEFAULTS):
        raise ValueError("Unknown experiment settings")
    for key in ("cv_folds", "batch_size", "max_epochs", "patience", "centrality_samples", "seed", "importance_repeats"):
        if type(settings[key]) is not int or settings[key] < (0 if key in {"seed", "importance_repeats"} else 1):
            raise ValueError(f"Invalid {key}")
    if settings["cv_folds"] < 3 or not 0 < settings["inner_fraction"] < 1:
        raise ValueError("Need at least three folds and a valid stopping fraction")
    output.mkdir(parents=True, exist_ok=True)
    try:
        rows = load_targets(root, align_manifest(root, load_prepared_dataset(root)))
    except (ValueError, OSError, KeyError) as exc:
        write_json(output / "input_validation_error.json", dict(stage="input alignment/provenance", reason=str(exc)))
        raise ValueError(f"Input validation failed; see {output / 'input_validation_error.json'}: {exc}") from exc
    if len(rows) != expected_cities or rows.split_group.nunique() != expected_groups:
        raise ValueError(f"Expected {expected_cities} cities/{expected_groups} groups; found {len(rows)}/{rows.split_group.nunique()}")
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    extraction = dict(samples=settings["centrality_samples"], seed=settings["seed"])
    config = dict(settings=settings, extraction=extraction, targets=TARGETS, feature_sets=FEATURE_SETS,
        comparisons=COMPARISONS, cohort=rows.to_dict("records"), source=source_info(), code_sha256=code_hash(),
        packages={**packages(), "python": platform.python_version()}, device=device,
        inputs={n: file_hash(root / n) for n in ["numbeo_traffic_index.csv", "traffic_index.csv",
                                               "processed/city_manifest.csv", "processed/metadata.json"]},
        previous_caches=previous_caches if previous_caches == "auto" else [str(Path(p).resolve()) for p in (previous_caches or [])],
        grids=dict(ridge=RIDGE_GRID, extra_trees=TREE_GRID))
    # JSON representation normalizes tuple/list differences before resume checks.
    config = json.loads(json.dumps(config))
    if run_id is None:
        run_id = ("run_" + fingerprint(config)[:12] if resume else
                  datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:6])
    if not run_id or Path(run_id).name != run_id or any(s in run_id for s in ("/", "\\")) or run_id in {".", ".."}:
        raise ValueError("RUN_ID must be a simple folder name")
    run = output / run_id
    if run.exists() and (not resume or not (run / "run.json").is_file()):
        raise ValueError("Existing/unrecognized run; choose a fresh RUN_ID")
    run.mkdir(exist_ok=True)
    lock_json(run / "run.json", config)
    prep = run / "preparation"
    prep.mkdir(exist_ok=True)
    if not verify_seal(prep):
        raw = prepare_features(root, rows, prep, extraction, previous_caches)
        folds = validate_folds(rows, make_folds(rows, settings["cv_folds"]))
        if folds.fold.nunique() != settings["cv_folds"]:
            raise ValueError("Insufficient groups for the requested outer folds")
        rows.to_csv(prep / "aligned_targets.csv", index=False)
        raw.to_csv(prep / "raw_features.csv", index=False)
        folds.to_csv(prep / "folds.csv", index=False)
        feature_quality(raw).to_csv(prep / "feature_quality.csv", index=False)
        write_json(prep / "feature_schema.json", feature_schema())
        write_json(prep / "feature_sets.json", FEATURE_SETS)
        write_json(prep / "audit.json", dict(cities=len(rows), geographic_groups=int(rows.split_group.nunique()),
            target_definitions=TARGETS, features=len(FEATURE_SETS["full"]), exclusions=0,
            evaluation="Internal group CV; every city retained; no untouched test set"))
        seal(prep)
    raw = pd.read_csv(prep / "raw_features.csv", float_precision="round_trip")
    folds = validate_folds(rows, pd.read_csv(prep / "folds.csv", keep_default_na=False))
    if raw.city_id.tolist() != rows.city_id.tolist():
        raise ValueError("Prepared feature/target ordering differs")
    experiment = dict(root=root, run=run, cohort=rows, folds=folds, settings=settings,
                      extraction=extraction, device=device, x=feature_matrix(raw))
    enforce_shared_protocol(experiment, expected_cities)
    print(f"Run: {run}\nTargets: Time Index and Traffic Index; no models trained yet", flush=True)
    return experiment


def fold_splits(train, valid, settings, fold, directory):
    if set(train.split_group) & set(valid.split_group):
        raise ValueError("Outer geographic groups overlap")
    cv = list(GroupKFold(min(3, train.split_group.nunique())).split(train, groups=train.split_group))
    inner = []
    for number, (fit_ids, valid_ids) in enumerate(cv):
        if set(train.iloc[fit_ids].split_group) & set(train.iloc[valid_ids].split_group):
            raise ValueError("Inner geographic groups overlap")
        inner.extend(dict(city_id=r.city_id, split_group=r.split_group, inner_fold=number)
                     for r in train.iloc[valid_ids].itertuples())
    fit, stop = inner_split(train, settings["seed"] + int(fold), settings["inner_fraction"])
    stopping = train[["city_id", "split_group"]].copy()
    stopping["role"] = np.where(stopping.city_id.isin(fit.city_id), "fit", "early_stop")
    directory.mkdir(parents=True, exist_ok=True)
    lock_json(directory / "split_protocol.json", dict(outer_train=train.city_id.tolist(), outer_valid=valid.city_id.tolist(),
        inner=inner, stopping=stopping.to_dict("records")))
    pd.DataFrame(inner).to_csv(directory / "inner_folds.csv", index=False)
    stopping.to_csv(directory / "stopping_split.csv", index=False)
    return cv, fit, stop


def tune(name, feature_set, x, y, settings, cv, directory):
    model = estimator(name, settings["seed"])
    if feature_set == "size":
        model.set_params(features=SubsetPreprocessor("size"))
    search = GridSearchCV(model, RIDGE_GRID if name == "ridge" else TREE_GRID,
        scoring="neg_mean_absolute_error", cv=cv, refit=True, n_jobs=1, error_score="raise")
    search.fit(x, y)
    pd.DataFrame(search.cv_results_).to_csv(directory / "inner_scores.csv", index=False)
    return search.best_estimator_, search.best_params_


def prediction_table(rows, estimates, target, feature_set, model, fold):
    table = rows[["city_id", "city", "country", "split_group"]].copy()
    table["target"], table["units"], table["feature_set"], table["model"], table["fold"] = target, TARGETS[target]["units"], feature_set, model, fold
    table["actual"], table["predicted"] = rows[target].to_numpy(), estimates
    table["residual"] = table.actual - table.predicted
    table["absolute_error"] = table.residual.abs()
    return table


def check_task(table, rows, target, feature_set, model, fold):
    if table.city_id.duplicated().any() or set(table.city_id) != set(rows.city_id):
        raise ValueError("Prediction city coverage differs")
    aligned = table.set_index("city_id").loc[rows.city_id]
    for key, value in dict(target=target, units=TARGETS[target]["units"], feature_set=feature_set, model=model, fold=fold).items():
        if not aligned[key].eq(value).all():
            raise ValueError(f"Prediction {key} mismatch")
    if (not np.array_equal(aligned.actual.to_numpy(), rows[target].to_numpy())
            or aligned.split_group.tolist() != rows.split_group.tolist()
            or not np.isfinite(aligned.predicted).all()
            or not np.allclose(aligned.residual, aligned.actual - aligned.predicted)
            or not np.allclose(aligned.absolute_error, aligned.residual.abs())):
        raise ValueError("Prediction targets/groups/residuals differ")


def run_commute_experiment(experiment, fit_final_models=True):
    """Fit only on training partitions; completed task directories resume independently."""
    rows, x, settings = experiment["cohort"], experiment["x"], experiment["settings"]
    tables = []
    for fold in sorted(experiment["folds"].fold.unique()):
        mask = experiment["folds"].fold.eq(fold).to_numpy()
        train, valid = rows.loc[~mask], rows.loc[mask]
        directory = experiment["run"] / f"fold_{fold}"
        cv, fit, stop = fold_splits(train, valid, settings, fold, directory)
        for target in TARGETS:
            for feature_set, name in COMPARISONS:
                task = directory / target / feature_set / name
                if not verify_seal(task):
                    task.mkdir(parents=True, exist_ok=True)
                    train_x, valid_x = subset(x.loc[train.city_id], feature_set), subset(x.loc[valid.city_id], feature_set)
                    parameters = {}
                    if name == "median":
                        fitted = DummyRegressor(strategy="median").fit(train_x, train[target])
                    elif name in ("ridge", "extra_trees"):
                        fitted, parameters = tune(name, feature_set, train_x, train[target], settings, cv, task)
                    else:
                        _, history, epochs = train_mlp(x.loc[fit.city_id], fit[target], settings, experiment["device"], settings["max_epochs"],
                                                       (x.loc[stop.city_id], stop[target]))
                        history.to_csv(task / "inner_history.csv", index=False)
                        fitted, history, _ = train_mlp(train_x, train[target], settings, experiment["device"], epochs)
                        history.to_csv(task / "refit_history.csv", index=False)
                        parameters = dict(epochs=epochs)
                    estimates = predict_mlp(fitted, valid_x, experiment["device"]) if name == "mlp" else fitted.predict(valid_x)
                    table = prediction_table(valid, estimates, target, feature_set, name, int(fold))
                    check_task(table, valid, target, feature_set, name, fold)
                    table.to_csv(task / "predictions.csv", index=False)
                    write_json(task / "selection.json", parameters)
                    save_commute_model(task, name, fitted, experiment["extraction"], target, feature_set,
                                       dict(city_ids=train.city_id.tolist(), parameters=parameters))
                    if name == "extra_trees" and settings["importance_repeats"]:
                        importance = permutation_importance(fitted, valid_x, valid[target], scoring="neg_mean_absolute_error",
                            n_repeats=settings["importance_repeats"], random_state=settings["seed"], n_jobs=1)
                        pd.DataFrame(dict(feature=valid_x.columns, importance_mean=importance.importances_mean,
                            importance_std=importance.importances_std)).to_csv(task / "importance.csv", index=False)
                    seal(task)
                    print(f"Finished fold {fold}: {target}/{feature_set}/{name}", flush=True)
                table = pd.read_csv(task / "predictions.csv", float_precision="round_trip")
                check_task(table, valid, target, feature_set, name, fold)
                tables.append(table)
    predictions = pd.concat(tables, ignore_index=True)
    from .commute_reports import make_reports
    summary = make_reports(experiment, predictions)
    if fit_final_models:
        finalize_commute_experiment(experiment)
    return summary, predictions


def finalize_commute_experiment(experiment):
    """Refit using parameter modes/median epochs from inner selections, never outer scores."""
    rows, x, settings = experiment["cohort"], experiment["x"], experiment["settings"]
    for target in TARGETS:
        for feature_set, name in COMPARISONS:
            selections = []
            for fold in sorted(experiment["folds"].fold.unique()):
                task = experiment["run"] / f"fold_{fold}" / target / feature_set / name
                if not verify_seal(task):
                    raise ValueError("Complete every outer task before fitting final models")
                selections.append(json.loads((task / "selection.json").read_text()))
            final = experiment["run"] / "final" / target / feature_set / name
            if verify_seal(final):
                continue
            final.mkdir(parents=True, exist_ok=True)
            values = subset(x, feature_set)
            if name == "mlp":
                parameters = dict(epochs=max(1, int(np.median([s["epochs"] for s in selections]))))
                fitted, history, _ = train_mlp(values, rows[target], settings, experiment["device"], parameters["epochs"])
                history.to_csv(final / "history.csv", index=False)
            elif name == "median":
                parameters = {}
                fitted = DummyRegressor(strategy="median").fit(values, rows[target])
            else:
                counts = Counter(json.dumps(s, sort_keys=True) for s in selections)
                parameters = json.loads(sorted(counts, key=lambda key: (-counts[key], key))[0])
                fitted = estimator(name, settings["seed"])
                if feature_set == "size":
                    fitted.set_params(features=SubsetPreprocessor("size"))
                fitted.set_params(**parameters).fit(values, rows[target])
            write_json(final / "selection.json", dict(parameters=parameters,
                rule="Mode of inner-selected conventional parameters; median inner-selected epochs; no independent final-fit score"))
            save_commute_model(final, name, fitted, experiment["extraction"], target, feature_set,
                               dict(city_ids=rows.city_id.tolist(), parameters=parameters))
            seal(final)
