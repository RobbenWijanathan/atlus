"""Nested geographic evaluation of graph-feature ordinal classification.

Reuses the road schema, extraction cache, preprocessing, group splitting and
artifact seals from experiments 01/02. No previous experiment is modified.
"""

import json
import platform
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline

from .data import file_hash, fingerprint, write_json
from .feature_experiment import check_predictions, feature_quality, packages, validate_folds
from .feature_models import FeaturePreprocessor
from .graph_data import GraphValidationError, align_manifest
from .graph_experiment import find_compatible_run, inner_split, lock_json, make_folds, seal, source_info, verify_seal
from .graph_statistics import (FEATURE_NAMES, cached_features, extraction_code_hash,
                               extraction_versions, feature_matrix, feature_schema)
from .ordinal_models import (CLASSIFIERS, CLASS_NAMES, LABEL_PROTOCOL, NEURAL_NAMES, class_ids,
    classification_metrics, estimator_probabilities, label_cutpoints, load_classifier,
    neural_probabilities, save_classifier, train_classifier, validate_probabilities)
from .prepare_data import load_prepared_dataset

DEFAULTS = dict(seed=42, cv_folds=5, n_classes=5, binning_method="quantile", batch_size=16,
                max_epochs=300, patience=30, centrality_samples=128, inner_fraction=.2)
GRIDS = dict(logistic={"C": [.1, 1., 10.]},
             extra_trees={"min_samples_leaf": [2, 5], "max_depth": [8, None]})
METRICS = ("macro_f1", "accuracy", "balanced_accuracy", "class_rank_mae", "quadratic_kappa", "within_one_class_accuracy")
COMPARISON_COLUMNS = ["city_id", "graph_path", "graph_sha256", "traffic_index", "split_group"]
MODEL_RULES = dict(hidden=[32, 16], dropout=.1, optimizer="Adam", learning_rate=.001, weight_decay=.001,
    softmax_loss="Cross entropy", ordinal_loss="Mean BCE across four cumulative targets",
    ordinal_head="Shared score minus ordered learned thresholds (softplus positive gaps)",
    decision="argmax five-class probability; ties choose lower class",
    stopping="Max macro-F1, then min class-rank MAE, then fewer epochs",
    final="Parameter mode (ties: sorted JSON); median epochs rounded down, at least one",
    regression_fallback="Fixed Ridge alpha=100; fit continuous target, bin with outer training cutpoints")


def implementation_hash():
    names = ("ordinal_experiment.py", "ordinal_models.py", "feature_experiment.py", "feature_models.py",
             "graph_experiment.py", "graph_data.py", "prepare_data.py", "graph_statistics.py", "graph_cleaning.py", "data.py")
    return fingerprint({name: Path(__file__).with_name(name).read_text(encoding="utf-8") for name in names})


def prior_fingerprints(directory):
    if directory is None or not Path(directory).is_dir():
        return dict(status="absent", directory=None if directory is None else str(directory))
    directory = Path(directory)
    # Include cache payloads/metadata and old fold seals, without loading old weights.
    paths = [p for p in directory.rglob("*") if p.is_file() and
             (p.suffix in {".csv", ".json"})]
    return dict(status="present", directory=str(directory.resolve()),
                sha256={p.relative_to(directory).as_posix(): file_hash(p) for p in sorted(paths)})


def same_cohort(expected, candidate):
    if candidate.city_id.duplicated().any() or set(candidate.city_id) != set(expected.city_id):
        raise ValueError("Exact city cohort differs")
    old = candidate.set_index("city_id").loc[expected.city_id].reset_index()
    for name in COMPARISON_COLUMNS:
        a, b = expected[name].to_numpy(), old[name].to_numpy()
        if not np.array_equal(a, b):
            raise ValueError(f"Previous {name} differs")


def compatible_previous(rows, directory, count, kind, required_folds=None):
    """Reject partial/mismatched comparisons; never subset historical OOF rows."""
    info = dict(kind=kind, directory=None if directory is None else str(directory), direct_comparison=False)
    if directory is None or not Path(directory).is_dir():
        return None, None, dict(**info, status="absent", reason="Previous run unavailable; historical context only")
    directory = Path(directory)
    try:
        config = json.loads((directory / "run.json").read_text())
        if kind == "graph_features" and config.get("schema") != feature_schema():
            raise ValueError("Previous graph-feature schema/order differs or is unrecorded")
        old = pd.read_csv(directory / "comparison_manifest.csv", keep_default_na=False)
        same_cohort(rows, old)
        # run.json's input manifest must describe the full evaluated training cohort.
        same_cohort(rows, pd.DataFrame(config["manifest"]))
        folds = validate_folds(rows, pd.read_csv(directory / "folds.csv", keep_default_na=False))
        if folds.fold.nunique() != count:
            raise ValueError("Requested/saved fold counts differ")
        if required_folds is not None and not np.array_equal(folds.fold, required_folds.fold):
            raise ValueError("Outer folds differ from the common classifier folds")
        info.update(status="folds_compatible", fold_sha256=file_hash(directory / "folds.csv"))
        if not (directory / "oof_predictions.csv").is_file():
            return folds, None, dict(**info, reason="OOF predictions absent; only folds reused")
        raw = pd.read_csv(directory / "oof_predictions.csv", keep_default_na=False)
        models = ["ridge", "extra_trees", "mlp"] if kind == "graph_features" else ["gnn"]
        raw = raw.loc[raw.model.isin(models)].copy()
        check_predictions(raw, rows, folds, models)
        # Exact target equality, beyond the legacy helper's numerical tolerance.
        for name in models:
            part = raw.loc[raw.model.eq(name)].set_index("city_id").loc[rows.city_id]
            if not np.array_equal(part.actual_traffic_index, rows.traffic_index):
                raise ValueError("Previous prediction targets differ")
        for fold in sorted(folds.fold.unique()):
            if not verify_seal(directory / f"fold_{fold}"):
                raise ValueError("Previous predictions lack completed fold integrity seals")
            saved = pd.read_csv(directory / f"fold_{fold}/predictions.csv", keep_default_na=False)
            for name in models:
                a = raw.loc[(raw.fold == fold) & raw.model.eq(name)].sort_values("city_id")
                b = saved.loc[saved.model.eq(name)].sort_values("city_id")
                if (a.city_id.tolist() != b.city_id.tolist() or
                        not np.array_equal(a.predicted_traffic_index, b.predicted_traffic_index)):
                    raise ValueError("OOF file disagrees with sealed fold predictions")
        info.update(status="compatible", direct_comparison=True,
                    prediction_sha256=file_hash(directory / "oof_predictions.csv"),
                    reason="Exact cohort, targets, graphs, groups, folds and sealed predictions verified")
        return folds, raw, info
    except (ValueError, KeyError, OSError, TypeError) as exc:
        info.update(status="incompatible", reason=str(exc))
        print(f"Rejected {kind} comparison: {exc}", flush=True)
        return None, None, info


def save_cutpoints(path, rows, role):
    cuts = label_cutpoints(rows.traffic_index)
    labels = class_ids(rows.traffic_index, cuts)
    lock_json(path, dict(role=role, training_city_ids=rows.city_id.tolist(),
        training_target_sha256=fingerprint(rows[["city_id", "traffic_index"]].to_dict("records")),
        cutpoints=cuts.tolist(), label_protocol=LABEL_PROTOCOL,
        training_class_counts=np.bincount(labels, minlength=5).tolist()))
    if len(np.unique(labels)) != 5:
        raise ValueError(f"Training partition lacks one of five classes: {path}. Review cohort/splits; no automatic fallback.")
    return cuts


def isolate(train, valid):
    if set(train.city_id) & set(valid.city_id) or set(train.split_group) & set(valid.split_group):
        raise ValueError("Geographic/city isolation failed")


def aligned_features(rows, raw):
    if rows.city_id.duplicated().any() or set(raw.city_id) != set(rows.city_id):
        raise ValueError("City/feature/label alignment mismatch")
    return feature_matrix(raw).loc[rows.city_id]


def start_ordinal_experiment(dataset_root, output_root=None, settings=None, resume=True, run_id=None,
                             previous_feature_run="auto", previous_gnn_run="auto", device=None):
    root = Path(dataset_root).resolve()
    output = Path(output_root or root / "outputs/graph_ordinal").resolve()
    if output != root / "outputs/graph_ordinal":
        raise ValueError("OUTPUT_ROOT must be DATASET_ROOT/outputs/graph_ordinal")
    settings = {**DEFAULTS, **(settings or {})}
    if set(settings) != set(DEFAULTS) or settings["n_classes"] != 5 or settings["binning_method"] != "quantile":
        raise ValueError("Use the declared settings and fixed five-class quantile task")
    for name in ("seed", "cv_folds", "batch_size", "max_epochs", "patience", "centrality_samples"):
        if type(settings[name]) is not int or settings[name] < (0 if name == "seed" else 1):
            raise ValueError(f"Invalid setting {name}")
    if settings["cv_folds"] < 3 or not 0 < settings["inner_fraction"] < 1:
        raise ValueError("Need at least three outer folds and a valid stopping fraction")
    manifest = align_manifest(root, load_prepared_dataset(root))
    if previous_feature_run == "auto":
        previous_feature_run = find_compatible_run(root, "graph_features", manifest, settings)
    if previous_gnn_run == "auto":
        previous_gnn_run = find_compatible_run(root, "graph_gnn", manifest, settings)
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    extraction = dict(samples=settings["centrality_samples"], seed=settings["seed"])
    config = dict(settings=settings, extraction=extraction, feature_schema=feature_schema(),
        manifest=manifest.to_dict("records"), label_protocol=LABEL_PROTOCOL, grids=GRIDS, model_rules=MODEL_RULES,
        code_sha256=implementation_hash(), packages={**packages(), "python": platform.python_version()}, source=source_info(), device=device,
        input_sha256={n: file_hash(root / n) for n in ["traffic_index.csv", "processed/city_manifest.csv", "processed/metadata.json"]},
        previous_features=prior_fingerprints(previous_feature_run), previous_gnn=prior_fingerprints(previous_gnn_run))
    if run_id is None:
        run_id = ("run_" + fingerprint(config)[:12] if resume else
                  datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:6])
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
        raise ValueError("RUN_ID must be a simple directory name")
    run = output / run_id
    if run.exists() and (not resume or not (run / "run.json").is_file()):
        raise ValueError("Unrecognized/existing run; choose a separate fresh directory")
    run.mkdir(parents=True, exist_ok=True)
    lock_json(run / "run.json", config)
    prep = run / "preparation"
    prep.mkdir(exist_ok=True)
    if verify_seal(prep):
        rows = pd.read_csv(prep / "comparison_manifest.csv", keep_default_na=False)
        raw = pd.read_csv(prep / "raw_features.csv")
        folds = validate_folds(rows, pd.read_csv(prep / "folds.csv", keep_default_na=False))
        previous = pd.read_csv(prep / "previous_predictions.csv") if (prep / "previous_predictions.csv").exists() else None
        print("Reused integrity-verified preparation", flush=True)
    else:
        raw, kept, exclusions, audits, reuse = [], [], [], [], []
        repeated = set(manifest.loc[manifest.graph_sha256.duplicated(keep=False), "graph_sha256"])
        old_cache = Path(previous_feature_run) / "cache" if previous_feature_run is not None else None
        for i, record in enumerate(manifest.to_dict("records"), 1):
            city, digest = record["city_id"], record["graph_sha256"]
            path = (root / record["graph_path"]).resolve()
            if not path.is_relative_to(root) or path.stem != city or file_hash(path) != digest:
                raise ValueError(f"Unsafe/changed/misaligned graph {city}")
            try:
                if digest in repeated:
                    raise GraphValidationError("Byte-identical graph assigned to multiple cities; review identity")
                result, decision = None, dict(city_id=city, status="extracted_or_current_cache")
                if old_cache is not None and old_cache.is_dir():
                    files = [old_cache / f"{city}.json", old_cache / f"{city}.meta.json"]
                    if all(p.is_file() for p in files):
                        try:
                            result = cached_features(path, old_cache, city, digest, **extraction)
                            decision.update(status="reused_verified_cache", source=str(old_cache),
                                            sha256={p.name: file_hash(p) for p in files})
                        except (ValueError, KeyError, OSError) as exc:
                            decision.update(status="rejected_old_cache_then_extracted", reason=str(exc))
                    else:
                        decision.update(status="old_cache_missing_then_extracted")
                if result is None:
                    result = cached_features(path, prep / "cache", city, digest, **extraction)
                features, audit = result
                if list(features) != list(FEATURE_NAMES):
                    raise ValueError("Cached feature ordering differs from schema")
                raw.append(dict(city_id=city, **features))
                kept.append(record)
                audits.append(dict(city_id=city, **audit))
                reuse.append(decision)
            except GraphValidationError as exc:
                exclusions.append(dict(city_id=city, graph_path=record["graph_path"], reason=str(exc)))
            if i % 10 == 0 or i == len(manifest):
                print(f"Validated graph features {i}/{len(manifest)}", flush=True)
        pd.DataFrame(exclusions, columns=["city_id", "graph_path", "reason"]).to_csv(prep / "exclusions.csv", index=False)
        if not kept:
            raise ValueError("No valid graphs; inspect exclusions.csv")
        rows, raw = pd.DataFrame(kept), pd.DataFrame(raw)
        count = min(settings["cv_folds"], rows.split_group.nunique())
        prior_folds, _, feature_info = compatible_previous(rows, previous_feature_run, count, "graph_features")
        # Prefer experiment 02; a compatible GNN can supply folds when 02 is absent.
        gnn_folds, _, _ = compatible_previous(rows, previous_gnn_run, count, "graph_gnn")
        folds = prior_folds if prior_folds is not None else gnn_folds
        if folds is None:
            folds = make_folds(rows, count)
        folds = validate_folds(rows, folds)
        previous_parts, evidence = [], []
        for directory, kind in [(previous_feature_run, "graph_features"), (previous_gnn_run, "graph_gnn")]:
            _, predictions, info = compatible_previous(rows, directory, count, kind, folds)
            evidence.append(info)
            if predictions is not None:
                predictions["model"] = kind + "_" + predictions.model
                previous_parts.append(predictions)
        previous = pd.concat(previous_parts, ignore_index=True) if previous_parts else None
        if previous is not None:
            previous.to_csv(prep / "previous_predictions.csv", index=False)
        write_json(prep / "previous_comparisons.json", evidence)
        write_json(prep / "cache_provenance.json", reuse)
        write_json(prep / "feature_schema.json", feature_schema())
        write_json(prep / "packages.json", config["packages"])
        write_json(prep / "prepared_provenance.json", json.loads((root / "processed/metadata.json").read_text()))
        write_json(prep / "graph_audits.json", audits)
        write_json(prep / "model_definitions.json", MODEL_RULES)
        write_json(prep / "audit.json", dict(input_cities=len(manifest), cities=len(rows),
            geographic_groups=int(rows.split_group.nunique()), features=len(FEATURE_NAMES), exclusions=exclusions,
            excluded_cities=len(manifest)-len(rows), input_groups=int(manifest.split_group.nunique()),
            outer_folds=int(folds.fold.nunique()),
            fold_source="graph_features" if prior_folds is not None else "graph_gnn" if gnn_folds is not None else "new deterministic GroupKFold",
            evaluation="Internal development estimates on previously inspected cities; no fresh untouched test"))
        rows.to_csv(prep / "comparison_manifest.csv", index=False)
        folds.to_csv(prep / "folds.csv", index=False)
        raw.to_csv(prep / "raw_features.csv", index=False)
        feature_quality(raw).to_csv(prep / "feature_quality.csv", index=False)
        # Descriptive only: never used to choose binning, models or settings.
        descriptive = []
        for name, cuts in [("quantile", label_cutpoints(rows.traffic_index)),
                           ("equal_width", np.linspace(rows.traffic_index.min(), rows.traffic_index.max(), 6)[1:-1])]:
            descriptive.extend(dict(method=name, class_id=i, class_name=CLASS_NAMES[i], count=int(n))
                               for i, n in enumerate(np.bincount(class_ids(rows.traffic_index, cuts), minlength=5)))
        pd.DataFrame(descriptive).to_csv(prep / "descriptive_class_counts.csv", index=False)
        seal(prep)
    x = aligned_features(rows, raw)
    print(f"Run: {run}\n{len(rows)} cities, {rows.split_group.nunique()} groups, {len(FEATURE_NAMES)} graph features", flush=True)
    return dict(root=root, run=run, cohort=rows, raw_features=raw, x=x, folds=folds, settings=settings,
                extraction=extraction, device=device, previous_predictions=previous)


def estimator(name, seed, parameters=None):
    parameters = parameters or {}
    if name == "logistic":
        model = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed, **parameters)
    elif name == "extra_trees":
        model = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=1, **parameters)
    else:
        raise ValueError("Unknown tuned classifier")
    return Pipeline([("features", FeaturePreprocessor()), ("model", model)])


def tune_classifier(name, rows, x, settings, directory):
    cv = GroupKFold(min(3, rows.split_group.nunique()))
    splits = list(cv.split(rows, groups=rows.split_group))
    partitions, assignments = [], []
    for fold, (fit, valid) in enumerate(splits):
        a, b = rows.iloc[fit], rows.iloc[valid]
        isolate(a, b)
        reference = directory / f"inner_{fold}_cutpoints.json"
        cuts = save_cutpoints(reference, a, "inner model-selection fit only")
        partitions.append((a, b, cuts))
        assignments.extend(dict(city_id=city, split_group=group, inner_fold=fold)
                           for city, group in zip(b.city_id, b.split_group))
    pd.DataFrame(assignments).to_csv(directory / "inner_folds.csv", index=False)
    scores, best, best_key = [], None, None
    for parameters in ParameterGrid(GRIDS[name]):
        values, errors = [], []
        for fold, (a, b, cuts) in enumerate(partitions):
            model = estimator(name, settings["seed"], parameters)
            model.fit(x.loc[a.city_id], class_ids(a.traffic_index, cuts))
            pred = estimator_probabilities(model, x.loc[b.city_id]).argmax(1)
            score = classification_metrics(class_ids(b.traffic_index, cuts), pred)
            scores.append(dict(parameters=json.dumps(parameters, sort_keys=True), inner_fold=fold,
                               macro_f1=score["macro_f1"], class_rank_mae=score["class_rank_mae"]))
            values.append(score["macro_f1"])
            errors.append(score["class_rank_mae"])
        key = (-float(np.mean(values)), float(np.mean(errors)), json.dumps(parameters, sort_keys=True))
        if best_key is None or key < best_key:
            best, best_key = parameters, key
    pd.DataFrame(scores).to_csv(directory / f"{name}_inner_scores.csv", index=False)
    return best


def prediction_table(rows, truth, probabilities, model, fold, reference, predicted=None):
    if len(rows) != len(truth):
        raise ValueError("Prediction/city alignment mismatch")
    if probabilities is None:
        p = np.full((len(rows), 5), np.nan)  # Binned regression has no class probabilities.
        pred = np.asarray(predicted, int)
    else:
        p = validate_probabilities(probabilities)
        if len(p) != len(rows):
            raise ValueError("Probability/city alignment mismatch")
        pred = p.argmax(1)
    table = rows[["city_id", "city", "country", "split_group"]].copy()
    table["model"], table["fold"] = model, int(fold)
    table["actual_traffic_index"] = rows.traffic_index.to_numpy()
    table["true_class_id"], table["predicted_class_id"] = truth, pred
    table["true_class_name"] = [CLASS_NAMES[int(i)] for i in truth]
    table["predicted_class_name"] = [CLASS_NAMES[int(i)] for i in pred]
    table["class_rank_error"] = np.asarray(truth) - pred
    table["absolute_class_rank_error"] = table.class_rank_error.abs()
    for i in range(5):
        table[f"probability_class_{i}"] = p[:, i]
    table["probability_reason"] = "Unavailable for deterministic binned regression" if probabilities is None else "Not assessed for calibration"
    table["cutpoint_reference"] = reference
    return table


def constant_classifier(name, labels, x):
    constant = int(np.bincount(labels, minlength=5).argmax()) if name == "majority" else int(np.floor(np.median(labels)))
    return DummyClassifier(strategy="constant", constant=constant).fit(x, labels)


def run_ordinal_experiment(experiment, fit_final_models=True):
    run, rows, x = experiment["run"], experiment["cohort"], experiment["x"]
    folds, settings, device = experiment["folds"], experiment["settings"], experiment["device"]
    if not verify_seal(run / "preparation"):
        raise ValueError("Preparation is incomplete")
    tables, selections = [], []
    for fold in sorted(folds.fold.unique()):
        directory = run / f"fold_{fold}"
        mask = folds.fold.to_numpy() == fold
        train, valid = rows.loc[~mask].copy(), rows.loc[mask].copy()
        isolate(train, valid)
        if verify_seal(directory):
            predictions = pd.read_csv(directory / "predictions.csv")
            selected = json.loads((directory / "selection.json").read_text())
            print(f"Reused completed ordinal fold {fold}", flush=True)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            cuts = save_cutpoints(directory / "outer_cutpoints.json", train, "outer training only")
            train_labels, truth = class_ids(train.traffic_index, cuts), class_ids(valid.traffic_index, cuts)
            pd.DataFrame([dict(partition=role, class_id=i, count=int(n))
                for role, labels in [("training", train_labels), ("validation", truth)]
                for i, n in enumerate(np.bincount(labels, minlength=5))]).to_csv(directory / "class_counts.csv", index=False)
            fit, stop = inner_split(train, settings["seed"] + int(fold), settings["inner_fraction"])
            isolate(fit, stop)
            pd.concat([fit.assign(partition="fit"), stop.assign(partition="stopping")])[
                ["city_id", "split_group", "partition"]].to_csv(directory / "stopping_split.csv", index=False)
            inner_cuts = save_cutpoints(directory / "stopping_cutpoints.json", fit, "neural fit only")
            selected, parts = {}, []
            tx, vx = x.loc[train.city_id], x.loc[valid.city_id]
            for name in CLASSIFIERS:
                if name in ("majority", "median_class"):
                    model = constant_classifier(name, train_labels, tx)
                    p = estimator_probabilities(model, vx)
                elif name in GRIDS:
                    selected[name] = tune_classifier(name, train, x, settings, directory)
                    model = estimator(name, settings["seed"], selected[name]).fit(tx, train_labels)
                    p = estimator_probabilities(model, vx)
                else:
                    _, history, epochs = train_classifier(name, x.loc[fit.city_id], class_ids(fit.traffic_index, inner_cuts),
                        settings, device, settings["max_epochs"], (x.loc[stop.city_id], class_ids(stop.traffic_index, inner_cuts)))
                    history.to_csv(directory / f"{name}_stopping_history.csv", index=False)
                    selected[name] = int(epochs)
                    model, history, _ = train_classifier(name, tx, train_labels, settings, device, epochs)
                    history.to_csv(directory / f"{name}_refit_history.csv", index=False)
                    p = neural_probabilities(model, vx, device)
                save_classifier(directory / "models", name, model, experiment["extraction"], cuts,
                    dict(city_ids=train.city_id.tolist(), selected=selected.get(name), fold=int(fold)))
                parts.append(prediction_table(valid, truth, p, name, fold, f"fold_{fold}/outer_cutpoints.json"))
            # A modest fixed regression comparator is always available; no outer selection.
            ridge = Pipeline([("features", FeaturePreprocessor()), ("model", Ridge(alpha=100.))]).fit(tx, train.traffic_index)
            import joblib
            joblib.dump(ridge, directory / "ridge_regression.joblib")
            continuous = ridge.predict(vx)
            ridge_table = prediction_table(valid, truth, None, "current_ridge_binned", fold,
                f"fold_{fold}/outer_cutpoints.json", class_ids(continuous, cuts))
            ridge_table["continuous_regression_prediction"] = continuous
            parts.append(ridge_table)
            old = experiment["previous_predictions"]
            if old is not None:
                for name, part in old.loc[old.fold.eq(fold)].groupby("model"):
                    part = part.set_index("city_id").loc[valid.city_id]
                    binned = prediction_table(valid, truth, None, name + "_binned", fold,
                        f"fold_{fold}/outer_cutpoints.json", class_ids(part.predicted_traffic_index, cuts))
                    binned["continuous_regression_prediction"] = part.predicted_traffic_index.to_numpy()
                    parts.append(binned)
            predictions = pd.concat(parts, ignore_index=True)
            predictions.to_csv(directory / "predictions.csv", index=False)
            write_json(directory / "selection.json", selected)
            seal(directory)
            print(f"Completed ordinal fold {fold}: {selected}", flush=True)
        selections.append(selected)
        tables.append(predictions)
    predictions = pd.concat(tables, ignore_index=True)
    summary = summarize_predictions(predictions, rows, run)
    if fit_final_models:
        fit_final(experiment, selections)
    return summary, predictions


def finalize_ordinal_experiment(experiment):
    selections = []
    for fold in sorted(experiment["folds"].fold.unique()):
        directory = experiment["run"] / f"fold_{fold}"
        if not verify_seal(directory):
            raise ValueError("Complete all outer folds before fitting deployment models")
        selections.append(json.loads((directory / "selection.json").read_text()))
    fit_final(experiment, selections)


def fit_final(experiment, selections):
    directory, rows, x = experiment["run"] / "final", experiment["cohort"], experiment["x"]
    if verify_seal(directory):
        return
    directory.mkdir(exist_ok=True)
    cuts = save_cutpoints(directory / "label_cutpoints.json", rows, "complete retained development cohort; frozen deployment labels")
    y, selected = class_ids(rows.traffic_index, cuts), {}
    for name in CLASSIFIERS:
        if name in ("majority", "median_class"):
            model = constant_classifier(name, y, x)
        elif name in GRIDS:
            counts = Counter(json.dumps(s[name], sort_keys=True) for s in selections)
            parameters = json.loads(sorted(counts, key=lambda key: (-counts[key], key))[0])
            selected[name] = parameters
            model = estimator(name, experiment["settings"]["seed"], parameters).fit(x, y)
        else:
            epochs = max(1, int(np.median([s[name] for s in selections])))
            selected[name] = epochs
            model, history, _ = train_classifier(name, x, y, experiment["settings"], experiment["device"], epochs)
            history.to_csv(directory / f"{name}_history.csv", index=False)
        save_classifier(directory, name, model, experiment["extraction"], cuts,
                        dict(city_ids=rows.city_id.tolist(), selected=selected.get(name)))
        before = neural_probabilities(model, x.iloc[:3]) if name in NEURAL_NAMES else estimator_probabilities(model, x.iloc[:3])
        loaded, _ = load_classifier(directory, name)
        after = neural_probabilities(loaded, x.iloc[:3]) if name in NEURAL_NAMES else estimator_probabilities(loaded, x.iloc[:3])
        if not np.allclose(before, after, rtol=0, atol=1e-7):
            raise ValueError("Saved-model reload changed probabilities")
    write_json(directory / "selection.json", selected)
    write_json(directory / "reload_check.json", dict(status="passed", models=list(CLASSIFIERS), absolute_tolerance=1e-7,
        note="Fitted-model consistency, not independent performance"))
    seal(directory)


def summarize_predictions(predictions, rows, run):
    report = run / "reports"
    if verify_seal(report):
        return pd.read_csv(report / "model_comparison.csv", index_col="model")
    report.mkdir(exist_ok=True)
    records, details, per_class = [], [], []
    models = sorted(predictions.model.unique())
    for name in models:
        part = predictions[predictions.model.eq(name)]
        if part.city_id.duplicated().any() or set(part.city_id) != set(rows.city_id):
            raise ValueError("OOF models have different city cohorts")
        for fold, block in [(int(f), b) for f, b in part.groupby("fold")] + [("pooled", part)]:
            score = classification_metrics(block.true_class_id, block.predicted_class_id)
            record = dict(model=name, fold=fold, cities=len(block), geographic_groups=int(block.split_group.nunique()),
                          **{key: score[key] for key in METRICS})
            details.append(dict(**record, **{key: score[key] for key in ("undefined_reasons", "per_class", "confusion_matrix")}))
            if fold != "pooled":
                records.append(record)
            per_class.extend(dict(model=name, fold=fold, **c) for c in score["per_class"])
    scores = pd.DataFrame(records)
    summary = scores.groupby("model")[list(METRICS)].agg(["mean", "std", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    for record in details:
        if record["fold"] == "pooled":
            for key in METRICS:
                summary.loc[record["model"], f"pooled_oof_{key}"] = record[key]
    summary["cities"], summary["geographic_groups"] = len(rows), rows.split_group.nunique()
    summary.to_csv(report / "model_comparison.csv")
    scores.to_csv(report / "fold_metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(report / "per_class_metrics.csv", index=False)
    predictions.to_csv(report / "oof_predictions.csv", index=False)
    write_json(report / "metrics.json", details)
    summary_records = json.loads(summary.reset_index().to_json(orient="records"))
    for record in summary_records:
        reasons = {}
        for key in METRICS:
            count = record[f"{key}_count"]
            if count == 0:
                reasons[f"{key}_mean"] = "No folds have a defined value"
            if count < 2:
                reasons[f"{key}_std"] = "Fewer than two defined fold values (sample SD)"
            if record.get(f"pooled_oof_{key}") is None:
                reasons[f"pooled_oof_{key}"] = "See pooled undefined_reasons in metrics.json"
        record["undefined_reasons"] = reasons
    write_json(report / "summary.json", summary_records)
    paired = []
    for metric in METRICS:
        pivot = scores.pivot(index="fold", columns="model", values=metric)
        for name in NEURAL_NAMES:
            for baseline in models:
                if baseline != name:
                    paired.extend(dict(metric=metric, model=name, baseline=baseline, fold=int(fold),
                        difference=None if pd.isna(value) else float(value))
                        for fold, value in (pivot[name] - pivot[baseline]).items())
    pd.DataFrame(paired).to_csv(report / "paired_fold_differences.csv", index=False)
    predictions.sort_values("absolute_class_rank_error", ascending=False).groupby("model").head(10).to_csv(report / "largest_errors.csv", index=False)
    frequencies = []
    extremes = []
    for name, part in predictions.groupby("model"):
        frequencies.extend(dict(model=name, class_id=i, count=int(n))
                           for i, n in enumerate(np.bincount(part.predicted_class_id, minlength=5)))
        for i in [0, 4]:
            block = part[part.true_class_id.eq(i)]
            extremes.append(dict(model=name, true_class_id=i, cities=len(block),
                recall=float(block.predicted_class_id.eq(i).mean()) if len(block) else None,
                class_rank_mae=float(block.absolute_class_rank_error.mean()) if len(block) else None))
    pd.DataFrame(frequencies).to_csv(report / "predicted_class_frequencies.csv", index=False)
    pd.DataFrame(extremes).to_csv(report / "extreme_levels.csv", index=False)
    plots(predictions, rows, run, report, summary)
    ordinal = summary.loc["ordinal_mlp", "macro_f1_mean"]
    comparisons = [f"Evaluated {len(rows)} cities in {rows.split_group.nunique()} geographic groups using internal group CV. Older-cohort scores cannot establish improvement."]
    for name in models:
        if name != "ordinal_mlp":
            other = summary.loc[name, "macro_f1_mean"]
            comparisons.append(f"Ordinal MLP {'exceeds' if ordinal > other else 'ties' if ordinal == other else 'loses to'} {name} in mean fold macro-F1 ({ordinal:.3f} versus {other:.3f}).")
    text = "\n".join(comparisons) + "\n\nInternal model-development estimates on previously inspected cities. Fold SD is descriptive, not an independent-sample significance test. Fold-specific labels have different absolute Traffic Index boundaries. Macro-F1 uses all five labels with zero_division=0; undefined per-class values are null with reasons. Balanced accuracy is null when a true class is absent. Undefined kappa is null with a reason in metrics.json. Summary nulls have reasons in summary.json. Binned regression probabilities are unavailable, saved blank with a reason. Probabilities were not assessed for calibration. Class-rank MAE is not Traffic Index MAE. Classification does not create additional information from graphs.\n\nApproximate city-centre crops, unequal coverage, crop-boundary dead ends, divided-road/intersection representation, city-label versus graph-footprint mismatch, uncertain collection dates, and unobserved demand/public transport limit interpretation. Junction spacing describes proximity; shortest paths describe accessibility; centrality is not measured traffic volume; rectangular grids can have low triangle clustering; hull area is not official urban area.\n"
    (report / "interpretation.md").write_text(text, encoding="utf-8")
    seal(report)
    return summary


def plots(predictions, rows, run, report, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(report / name, dpi=140)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].hist(rows.traffic_index, bins=20)
    axes[0].set(xlabel="Original Traffic Index", ylabel="Cities")
    cut_rows, counts = [], []
    for directory in sorted(run.glob("fold_*")):
        cuts = json.loads((directory / "outer_cutpoints.json").read_text())["cutpoints"]
        cut_rows.append([int(directory.name.split("_")[-1]), *cuts])
        frame = pd.read_csv(directory / "class_counts.csv")
        frame["fold"] = int(directory.name.split("_")[-1])
        counts.append(frame)
    cut_table = pd.DataFrame(cut_rows, columns=["fold", "c0", "c1", "c2", "c3"])
    cut_table.to_csv(report / "outer_cutpoints.csv", index=False)
    pd.concat(counts).to_csv(report / "outer_class_counts.csv", index=False)
    for column in ["c0", "c1", "c2", "c3"]:
        axes[1].plot(cut_table.fold, cut_table[column], marker="o", label=column)
    axes[1].set(xlabel="Outer fold", ylabel="Training Traffic Index cutpoint")
    axes[1].legend()
    save(fig, "target_and_cutpoints.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ordered = summary.sort_values("macro_f1_mean")
    axes[0].barh(ordered.index, ordered.macro_f1_mean, xerr=ordered.macro_f1_std.fillna(0))
    axes[0].set(xlabel="Macro-F1 (fold mean and SD)", xlim=(0, 1), title=f"{len(rows)} cities; {rows.split_group.nunique()} groups")
    for name, part in predictions.groupby("model"):
        axes[1].plot(range(5), np.bincount(part.predicted_class_id, minlength=5), marker="o", label=name)
    axes[1].set(xlabel="Predicted class", ylabel="OOF cities", xticks=range(5))
    axes[1].legend(fontsize=6)
    save(fig, "model_comparison.png")
    class_counts = pd.concat(counts)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for axis, role in zip(axes, ["training", "validation"]):
        for fold, frame in class_counts[class_counts.partition.eq(role)].groupby("fold"):
            axis.plot(frame.class_id, frame["count"], marker="o", label=f"fold {fold}")
        axis.set(title=role, xlabel="Relative class", ylabel="Cities", xticks=range(5))
        axis.legend(fontsize=7)
    save(fig, "class_distributions.png")
    for name, part in predictions.groupby("model"):
        score = classification_metrics(part.true_class_id, part.predicted_class_id)
        matrix = np.array(score["confusion_matrix"])
        normalized = np.divide(matrix, matrix.sum(1, keepdims=True), out=np.zeros_like(matrix, float), where=matrix.sum(1, keepdims=True) != 0)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
        for axis, values, title in [(axes[0], matrix, "Counts"), (axes[1], normalized, "Row-normalized (absent rows=0)")]:
            axis.imshow(values, vmin=0, cmap="Blues")
            for i in range(5):
                for j in range(5):
                    axis.text(j, i, f"{values[i,j]:.2f}" if title.startswith("Row") else str(values[i,j]), ha="center", fontsize=7)
            axis.set(title=title, xlabel="Predicted class", ylabel="True class", xticks=range(5), yticks=range(5))
        axes[2].scatter(part.true_class_id, part.predicted_class_id, s=15, alpha=.15)
        axes[2].plot([0, 4], [0, 4], color="grey")
        axes[2].set(xlabel="True class", ylabel="Predicted class", xticks=range(5), yticks=range(5))
        fig.suptitle(name)
        save(fig, f"confusion_{name}.png")
        np.savetxt(report / f"confusion_raw_{name}.csv", matrix, delimiter=",", fmt="%d")
        np.savetxt(report / f"confusion_normalized_{name}.csv", normalized, delimiter=",")
    fig, ax = plt.subplots(figsize=(8, 3))
    for name, part in predictions.groupby("model"):
        score = classification_metrics(part.true_class_id, part.predicted_class_id)
        ax.plot(range(5), [c["recall"] for c in score["per_class"]], marker="o", label=name)
    ax.set(xlabel="True class", ylabel="Recall", xticks=range(5), ylim=(0, 1))
    ax.legend(fontsize=6)
    save(fig, "per_class_recall.png")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for i, name in enumerate(NEURAL_NAMES):
        for directory in sorted(run.glob("fold_*")):
            history = pd.read_csv(directory / f"{name}_stopping_history.csv")
            axes[i, 0].plot(history.epoch, history.train_loss, label=directory.name)
            axes[i, 1].plot(history.epoch, history.stopping_macro_f1, label=directory.name)
        axes[i, 0].set(title=name, xlabel="Epoch", ylabel="Fit loss")
        axes[i, 1].set(xlabel="Epoch", ylabel="Stopping macro-F1")
        axes[i, 1].legend(fontsize=7)
    save(fig, "neural_histories.png")
