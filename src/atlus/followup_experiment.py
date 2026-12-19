"""Shared preparation and group-isolated execution for experiments 05-08."""

import json
import platform
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV

from .commute_experiment import (check_task, fold_splits, load_targets, prediction_table, prepare_features)
from .commute_models import TARGETS
from .data import file_hash, fingerprint, write_json
from .feature_experiment import DEFAULTS, packages, validate_folds
from .graph_data import align_manifest
from .graph_experiment import enforce_shared_protocol, lock_json, make_folds, seal, source_info, verify_seal
from .graph_statistics import FEATURE_NAMES, extraction_code_hash, feature_matrix, feature_schema
from .prepare_data import load_prepared_dataset
from .road_attributes import cached_attributes, eligible_families, implementation_hash as attribute_hash, schema as attribute_schema
from .followup_models import (BOOST_GRID, ENSEMBLE_SEEDS, NEURAL_CONFIGS, conventional,
                              predict_fitted, save_model, train_network)
from .feature_experiment import RIDGE_GRID, TREE_GRID

OUTPUTS = {"05": "graph_data_audit", "06": "robust_graph_regression", "07": "road_attribute_features", "08": "small_neural_models"}


def implementation_hash():
    names = ("followup_experiment.py", "followup_models.py", "followup_reports.py", "followup_audit.py", "road_attributes.py",
             "commute_experiment.py", "commute_models.py", "commute_reports.py", "feature_models.py",
             "feature_experiment.py", "graph_experiment.py", "graph_data.py", "prepare_data.py", "data.py")
    return fingerprint(dict(extraction=extraction_code_hash(), **{
        name: Path(__file__).with_name(name).read_text(encoding="utf-8") for name in names}))


def start_followup(dataset_root, experiment_id, settings=None, resume=True, run_id=None,
                   device="cpu", expected_cities=342, expected_groups=334):
    if experiment_id not in OUTPUTS:
        raise ValueError("Use experiment_id 05, 06, 07 or 08")
    root = Path(dataset_root).resolve()
    output = root / "outputs" / OUTPUTS[experiment_id]
    output.mkdir(parents=True, exist_ok=True)
    settings = {**DEFAULTS, **(settings or {})}
    if set(settings) != set(DEFAULTS):
        raise ValueError("Unknown settings")
    for key, value in settings.items():
        if key == "inner_fraction":
            if not 0 < value < 1:
                raise ValueError("Invalid stopping fraction")
        elif type(value) is not int or value < (0 if key in {"seed", "importance_repeats"} else 1):
            raise ValueError(f"Invalid {key}")
    if settings["cv_folds"] < 3:
        raise ValueError("At least three outer folds are required")
    try:
        rows = load_targets(root, align_manifest(root, load_prepared_dataset(root)))
        if len(rows) != expected_cities or rows.split_group.nunique() != expected_groups:
            raise ValueError("City/group counts differ from the declared full cohort")
    except (ValueError, OSError, KeyError) as exc:
        write_json(output / "input_validation_error.json", dict(reason=str(exc)))
        raise
    inputs = {n: file_hash(root / n) for n in ("numbeo_traffic_index.csv", "traffic_index.csv", "processed/metadata.json", "processed/city_manifest.csv")}
    extraction = dict(samples=settings["centrality_samples"], seed=settings["seed"])
    base_config = dict(inputs=inputs, cohort=rows.to_dict("records"), extraction=extraction,
                       implementation=extraction_code_hash(), packages=packages(), schema=feature_schema())
    prep = root / "outputs/followup_preparation" / ("prep_" + fingerprint(base_config)[:12])
    prep.mkdir(parents=True, exist_ok=True)
    lock_json(prep / "config.json", base_config)
    if not verify_seal(prep):
        # Reuse 04's strict per-city cache validator; no source/cache is rewritten.
        raw = prepare_features(root, rows, prep, extraction, "auto")
        raw.to_csv(prep / "raw_features.csv", index=False)
        rows.to_csv(prep / "aligned_targets.csv", index=False)
        write_json(prep / "feature_schema.json", feature_schema())
        seal(prep)
    raw = pd.read_csv(prep / "raw_features.csv", float_precision="round_trip")
    if raw.city_id.tolist() != rows.city_id.tolist():
        raise ValueError("Shared feature cache is misaligned")
    folds = validate_folds(rows, make_folds(rows, settings["cv_folds"]))
    if folds.fold.nunique() != settings["cv_folds"]:
        raise ValueError("Requested fold count is unavailable")
    config = dict(experiment=experiment_id, cohort=rows.to_dict("records"), folds=folds.to_dict("records"),
        settings=settings, inputs=inputs, extraction=extraction, schema=feature_schema(), targets=TARGETS,
        packages=packages(), python=platform.python_version(), device=device, source=source_info(),
        code_sha256=implementation_hash(), attribute_schema=attribute_schema(), neural_presets=NEURAL_CONFIGS,
        ensemble_seeds=ENSEMBLE_SEEDS, grids=dict(ridge=RIDGE_GRID, trees=TREE_GRID, boosting=BOOST_GRID))
    if experiment_id == "05":
        config["audit_reference_inputs"] = {str(p.relative_to(root)): file_hash(p)
            for pattern in ("commute_structure/*/run.json", "commute_structure/*/reports/oof_predictions.csv",
                            "commute_structure/*/reports/complete.json") for p in (root / "outputs").glob(pattern)}
    config = json.loads(json.dumps(config))
    if run_id is None:
        run_id = ("run_" + fingerprint(config)[:12] if resume else
                  datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:6])
    if not run_id or Path(run_id).name != run_id or any(s in run_id for s in ("/", "\\")) or run_id in {".", ".."}:
        raise ValueError("Unsafe RUN_ID")
    run = output / run_id
    if run.exists() and (not resume or not (run / "run.json").is_file()):
        raise ValueError("Existing/unrecognized run; use a new ID")
    run.mkdir(exist_ok=True)
    lock_json(run / "run.json", config)
    rows.to_csv(run / "aligned_targets.csv", index=False)
    folds.to_csv(run / "folds.csv", index=False)
    experiment = dict(root=root, run=run, prep=prep, cohort=rows, folds=folds, settings=settings,
        extraction=extraction, device=device, experiment_id=experiment_id, x=feature_matrix(raw))
    enforce_shared_protocol(experiment, expected_cities)
    print(f"Experiment {experiment_id}: {run}", flush=True)
    return experiment


def prepare_attributes(experiment):
    root, rows = experiment["root"], experiment["cohort"]
    directory = root / "outputs/observed_road_attributes" / ("cache_" + fingerprint(dict(
        graphs=rows[["city_id", "graph_sha256"]].to_dict("records"), implementation=attribute_hash(), packages=packages()))[:12])
    directory.mkdir(parents=True, exist_ok=True)
    records, audits, errors = [], [], []
    for i, row in enumerate(rows.itertuples(), 1):
        try:
            result = cached_attributes(root / row.graph_path, row.city_id, row.graph_sha256, directory)
            records.append(dict(city_id=row.city_id, **result["features"]))
            audits.append(result["audit"])
        except Exception as exc:
            errors.append(dict(city_id=row.city_id, reason=f"{type(exc).__name__}: {exc}"))
        if i % 10 == 0 or i == len(rows):
            print(f"Audited observed road attributes {i}/{len(rows)}", flush=True)
    report = experiment["run"] / "attributes"
    report.mkdir(exist_ok=True)
    pd.DataFrame(errors, columns=["city_id", "reason"]).to_csv(report / "input_errors.csv", index=False)
    if errors:
        raise ValueError(f"Full-cohort attribute/graph audit failed; see {report / 'input_errors.csv'}")
    frame = pd.DataFrame(records).set_index("city_id").loc[rows.city_id]
    decisions, columns = eligible_families(frame)
    frame.to_csv(report / "observed_features.csv")
    pd.DataFrame(decisions).to_csv(report / "coverage_decisions.csv", index=False)
    write_json(report / "schema.json", attribute_schema())
    write_json(report / "graph_audits.json", audits)
    write_json(report / "provenance.json", dict(cache=str(directory), implementation=attribute_hash()))
    return frame, columns


def declarations(experiment, extra_columns=()):
    original = list(FEATURE_NAMES)
    specs = [dict(model="median", feature_set="original", columns=original, family="median")]
    number = experiment["experiment_id"]
    if number == "06":
        specs += [dict(model=name, feature_set="original", columns=original, family=name)
                  for name in ("et_squared", "et_absolute", "boost_absolute", "ridge", "blend_ridge_et")]
    elif number == "07":
        for features, columns in [("original", original), ("enriched", original + list(extra_columns))]:
            if features == "enriched" and not extra_columns:
                continue
            specs += [dict(model=name + "_" + features, feature_set=features, columns=columns, family=family)
                      for name, family in (("extra_trees", "et_squared"), ("mlp", "nn_reference"))]
    elif number == "08":
        specs += [dict(model="mlp_" + key, feature_set="original", columns=original, family="nn_" + key) for key in NEURAL_CONFIGS]
        specs += [dict(model=name, feature_set="original", columns=original, family=name)
                  for name in ("selected_single", "selected_ensemble")]
    else:
        raise ValueError("Notebook 05 audits data; use run_audit instead of training")
    return specs


def neural_selection(experiment, fit, stop, target, x, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if verify_seal(directory):
        return json.loads((directory / "selection.json").read_text())
    candidates = {}
    for key, config in NEURAL_CONFIGS.items():
        _, history, epochs = train_network(x.loc[fit.city_id], fit[target], experiment["settings"], config,
            seed=42, device=experiment["device"], validation=(x.loc[stop.city_id], stop[target]))
        history.to_csv(directory / f"{key}_inner_history.csv", index=False)
        candidates[key] = dict(epochs=int(epochs), mae=float(history.loc[history.epoch.eq(epochs), "inner_validation_mae"].iloc[0]))
    chosen = min(candidates, key=lambda key: (candidates[key]["mae"], list(NEURAL_CONFIGS).index(key)))
    result = dict(selected=chosen, candidates=candidates, fit_city_ids=fit.city_id.tolist(), stop_city_ids=stop.city_id.tolist())
    write_json(directory / "selection.json", result)
    seal(directory)
    return result


def tune_model(name, x, y, settings, cv, directory):
    model, grid = conventional(name, tuple(x.columns), settings["seed"])
    search = GridSearchCV(model, grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=1, refit=True, error_score="raise")
    search.fit(x, y)
    pd.DataFrame(search.cv_results_).to_csv(directory / "inner_scores.csv", index=False)
    return search.best_estimator_, dict(parameters=search.best_params_)


def fit_comparison(experiment, spec, target, train, x, directory, cv=None, fit=None, stop=None, selection=None):
    """selection=None selects inside training; a saved selection performs a final refit."""
    family, settings = spec["family"], experiment["settings"]
    values = x.loc[train.city_id, spec["columns"]]
    if family == "median":
        return DummyRegressor(strategy="median").fit(values, train[target]), {}
    if family in ("et_squared", "et_absolute", "boost_absolute", "ridge"):
        if selection is None:
            return tune_model(family, values, train[target], settings, cv, directory)
        model, _ = conventional(family, tuple(values.columns), settings["seed"])
        return model.set_params(**selection["parameters"]).fit(values, train[target]), selection
    if family == "blend_ridge_et":
        members, records = [], {}
        for name in ("ridge", "et_squared"):
            path = directory / name
            path.mkdir(exist_ok=True)
            child = dict(spec, family=name)
            model, record = fit_comparison(experiment, child, target, train, x, path, cv, fit, stop,
                                          None if selection is None else selection[name])
            members.append(model)
            records[name] = record
        return members, records  # Equal weights in original target units, fixed in advance.
    if selection is None:
        if family.startswith("nn_"):
            key = family.removeprefix("nn_")
            _, history, epochs = train_network(x.loc[fit.city_id, spec["columns"]], fit[target], settings, NEURAL_CONFIGS[key],
                seed=42, device=experiment["device"], validation=(x.loc[stop.city_id, spec["columns"]], stop[target]))
            history.to_csv(directory / "inner_history.csv", index=False)
            selection = dict(config=key, epochs=int(epochs))
        else:
            raise ValueError("Selected neural models require a training-only selection")
    seeds = ENSEMBLE_SEEDS if family == "selected_ensemble" else (42,)
    members = []
    for seed in seeds:
        fitted, history, _ = train_network(values, train[target], settings, NEURAL_CONFIGS[selection["config"]],
            seed=seed, device=experiment["device"], epochs=selection["epochs"])
        history.to_csv(directory / f"refit_history_{seed}.csv", index=False)
        members.append(fitted)
    return members if len(members) > 1 else members[0], selection


def run_followup(experiment, fit_final_models=True):
    if experiment["experiment_id"] == "05":
        from .followup_audit import run_audit
        return run_audit(experiment)
    x, extra_columns = experiment["x"].copy(), []
    if experiment["experiment_id"] == "07":
        extra, extra_columns = prepare_attributes(experiment)
        for name in extra_columns:
            x[name] = extra[name]
    specs = declarations(experiment, extra_columns)
    lock_json(experiment["run"] / "comparisons.json", json.loads(json.dumps(specs)))
    rows, tables = experiment["cohort"], []
    for fold in sorted(experiment["folds"].fold.unique()):
        mask = experiment["folds"].fold.eq(fold).to_numpy()
        train, valid = rows.loc[~mask], rows.loc[mask]
        fold_dir = experiment["run"] / f"fold_{fold}"
        cv, fit, stop = fold_splits(train, valid, experiment["settings"], fold, fold_dir)
        for target in TARGETS:
            chosen = None
            if experiment["experiment_id"] == "08":
                chosen = neural_selection(experiment, fit, stop, target, x, fold_dir / target / "neural_selection")
            for spec in specs:
                task = fold_dir / target / spec["model"]
                if not verify_seal(task):
                    task.mkdir(parents=True, exist_ok=True)
                    selection = None
                    if chosen is not None and spec["family"] != "median":
                        key = spec["family"].removeprefix("nn_") if spec["family"].startswith("nn_") else chosen["selected"]
                        selection = dict(config=key, epochs=chosen["candidates"][key]["epochs"])
                    fitted, record = fit_comparison(experiment, spec, target, train, x, task, cv, fit, stop, selection)
                    predictions = predict_fitted(fitted, x.loc[valid.city_id, spec["columns"]], experiment["device"])
                    table = prediction_table(valid, predictions, target, spec["feature_set"], spec["model"], int(fold))
                    check_task(table, valid, target, spec["feature_set"], spec["model"], fold)
                    table.to_csv(task / "predictions.csv", index=False)
                    write_json(task / "selection.json", record)
                    save_model(task, fitted, target, spec["columns"], experiment["extraction"], record, implementation_hash())
                    if spec["family"] in ("et_squared", "et_absolute", "boost_absolute") and experiment["settings"]["importance_repeats"]:
                        importance = permutation_importance(fitted, x.loc[valid.city_id, spec["columns"]], valid[target],
                            scoring="neg_mean_absolute_error", n_repeats=experiment["settings"]["importance_repeats"],
                            random_state=42, n_jobs=1)
                        pd.DataFrame(dict(feature=spec["columns"], mean=importance.importances_mean,
                            std=importance.importances_std)).to_csv(task / "importance.csv", index=False)
                    seal(task)
                    print(f"Finished {experiment['experiment_id']} fold {fold}: {target}/{spec['model']}", flush=True)
                table = pd.read_csv(task / "predictions.csv", float_precision="round_trip")
                check_task(table, valid, target, spec["feature_set"], spec["model"], fold)
                tables.append(table)
    predictions = pd.concat(tables, ignore_index=True)
    from .followup_reports import make_reports, consolidate
    summary = make_reports(experiment, predictions, specs)
    if fit_final_models:
        finalize(experiment, specs, x)
    consolidate(experiment)
    return summary, predictions


def mode(records):
    counts = Counter(json.dumps(r, sort_keys=True) for r in records)
    return json.loads(sorted(counts, key=lambda key: (-counts[key], key))[0])


def finalize(experiment, specs=None, x=None):
    if specs is None:
        specs = json.loads((experiment["run"] / "comparisons.json").read_text())
    if x is None:
        x = experiment["x"].copy()
        if experiment["experiment_id"] == "07":
            extra, columns = prepare_attributes(experiment)
            for name in columns:
                x[name] = extra[name]
    for target in TARGETS:
        for spec in specs:
            records = []
            for fold in sorted(experiment["folds"].fold.unique()):
                path = experiment["run"] / f"fold_{fold}" / target / spec["model"]
                if not verify_seal(path):
                    raise ValueError("Complete all outer tasks before final fitting")
                records.append(json.loads((path / "selection.json").read_text()))
            final = experiment["run"] / "final" / target / spec["model"]
            if verify_seal(final):
                continue
            family = spec["family"]
            if family == "median":
                selection = {}
            elif family.startswith("nn_") or family.startswith("selected_"):
                key = family.removeprefix("nn_") if family.startswith("nn_") else mode([r["config"] for r in records])
                epochs = []
                for fold, record in zip(sorted(experiment["folds"].fold.unique()), records):
                    if experiment["experiment_id"] == "08":
                        chosen = json.loads((experiment["run"] / f"fold_{fold}" / target / "neural_selection/selection.json").read_text())
                        epochs.append(chosen["candidates"][key]["epochs"])
                    else:
                        epochs.append(record["epochs"])
                selection = dict(config=key, epochs=max(1, int(np.median(epochs))))
            elif family == "blend_ridge_et":
                selection = {name: mode([r[name] for r in records]) for name in ("ridge", "et_squared")}
            else:
                selection = mode(records)
            final.mkdir(parents=True, exist_ok=True)
            fitted, selected = fit_comparison(experiment, spec, target, experiment["cohort"], x, final, selection=selection)
            write_json(final / "selection.json", dict(selection=selected, rule="Inner-selection parameter mode / architecture mode / median epochs; no independent final-fit score"))
            save_model(final, fitted, target, spec["columns"], experiment["extraction"], selected, implementation_hash())
            seal(final)
