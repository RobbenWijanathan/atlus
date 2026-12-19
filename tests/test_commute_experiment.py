"""Synthetic alignment, leakage, subset, resume, reporting, and offline-inference checks."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

import atlus.commute_experiment as experiment_source
from atlus.commute_experiment import (check_task, fold_splits, load_targets, prediction_table,
    run_commute_experiment, start_commute_experiment, tune)
from atlus.commute_models import (COMPARISONS, FEATURE_SETS, TARGETS, SubsetPreprocessor,
    predict_commute_from_graph, save_commute_model, subset)
from atlus.commute_reports import mae_skill, make_reports
from atlus.data import file_hash, write_json
from atlus.graph_experiment import seal
from atlus.graph_statistics import FEATURE_NAMES, cached_features
from test_feature_experiment import experiment_fixture


def fixture(root):
    rows = experiment_fixture(root)
    rows.to_csv(root / "processed/city_manifest.csv", index=False)
    pd.DataFrame({"City": rows.city + ", Testland", "Traffic Index": rows.traffic_index,
                  "Time Index(in minutes)": 20. + np.arange(len(rows)), "Rank": range(len(rows))}) \
        .iloc[::-1].to_csv(root / "numbeo_traffic_index.csv", index=False)
    return rows


def prepare(root, rows, **kwargs):
    with patch.object(experiment_source, "load_prepared_dataset", return_value=rows):
        return start_commute_experiment(root, settings=dict(cv_folds=3, centrality_samples=4,
            max_epochs=2, patience=1, importance_repeats=1), device="cpu", expected_cities=6, expected_groups=3, **kwargs)


class CommuteChecks(unittest.TestCase):
    def test_targets_align_by_identity_and_reject_missing_duplicate_changed_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            original = pd.read_csv(root / "numbeo_traffic_index.csv")
            aligned = load_targets(root, rows)
            np.testing.assert_array_equal(aligned.time_index, 20 + np.arange(6))
            np.testing.assert_array_equal(aligned.traffic_index, rows.traffic_index)
            variants = [original.iloc[:-1], pd.concat([original, original.iloc[:1]]),
                        original.assign(**{"Time Index(in minutes)": np.nan}),
                        original.assign(**{"Traffic Index": original["Traffic Index"] + 1})]
            for data in variants:
                data.to_csv(root / "numbeo_traffic_index.csv", index=False)
                with self.assertRaises(ValueError):
                    load_targets(root, rows)

    def test_subset_preprocessing_fits_training_only_and_disables_all_missing(self):
        columns = FEATURE_SETS["size"]
        train = pd.DataFrame([[1., 2., 3., np.nan], [3., 4., 5., np.nan]], columns=columns, index=["fit_a", "fit_b"])
        preprocessing = SubsetPreprocessor().fit(train)
        self.assertEqual(preprocessing.n_features_in_, 4)
        self.assertEqual(preprocessing.training_city_ids_, ["fit_a", "fit_b"])
        saved_medians, saved_scale = preprocessing.medians_.copy(), preprocessing.scaler_.scale_.copy()
        transformed = preprocessing.transform(pd.DataFrame([[1e9] * 4], columns=columns, index=["held_out"]))
        self.assertEqual(transformed.shape, (1, 8))
        self.assertEqual(transformed[0, 3], 0)
        self.assertEqual(transformed[0, 7], 0)
        np.testing.assert_array_equal(saved_medians, preprocessing.medians_)
        np.testing.assert_array_equal(saved_scale, preprocessing.scaler_.scale_)
        for bad in [train.assign(time_index=999), train[train.columns[::-1]]]:
            with self.assertRaisesRegex(ValueError, "subset"):
                preprocessing.transform(bad)

    def test_prepare_cache_reuse_common_splits_resume_and_tamper_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            old = root / "old_cache"
            row = rows.iloc[0]
            cached_features(root / row.graph_path, old, row.city_id, row.graph_sha256, samples=4)
            original = {p.name: p.read_bytes() for p in old.iterdir()}
            experiment = prepare(root, rows, previous_caches=[old], run_id="checks")
            self.assertEqual(len(experiment["cohort"]), 6)
            self.assertEqual(list(experiment["x"].columns), list(FEATURE_NAMES))
            self.assertNotIn("time_index", experiment["x"])
            provenance = json.loads((experiment["run"] / "preparation/cache_provenance.json").read_text())
            self.assertEqual(provenance[0]["status"], "reused_verified_cache")
            self.assertEqual(original, {p.name: p.read_bytes() for p in old.iterdir()})
            for fold in range(3):
                mask = experiment["folds"].fold.eq(fold)
                train, valid = experiment["cohort"].loc[~mask], experiment["cohort"].loc[mask]
                cv, fit, stop = fold_splits(train, valid, experiment["settings"], fold, experiment["run"] / f"fold_{fold}")
                self.assertFalse(set(fit.split_group) & set(stop.split_group))
                for a, b in cv:
                    self.assertFalse(set(train.iloc[a].split_group) & set(train.iloc[b].split_group))
            with patch.object(experiment_source, "prepare_features", side_effect=AssertionError("Re-extracted sealed data")):
                again = prepare(root, rows, previous_caches=[old], run_id="checks")
            self.assertEqual(experiment["run"], again["run"])
            labels = pd.read_csv(root / "numbeo_traffic_index.csv")
            labels["Time Index(in minutes)"] += 1
            labels.to_csv(root / "numbeo_traffic_index.csv", index=False)
            with self.assertRaisesRegex(ValueError, "stale"):
                prepare(root, rows, previous_caches=[old], run_id="checks")
            labels["Time Index(in minutes)"] -= 1
            labels.to_csv(root / "numbeo_traffic_index.csv", index=False)
            raw = experiment["run"] / "preparation/raw_features.csv"
            raw.write_text(raw.read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Modified"):
                prepare(root, rows, previous_caches=[old], run_id="checks")

    def test_invalid_graph_stops_full_cohort_with_exclusion_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            path = root / rows.iloc[0].graph_path
            path.write_bytes(b"not GraphML")
            rows.loc[0, "graph_sha256"] = file_hash(path)
            with self.assertRaisesRegex(ValueError, "Full-cohort"):
                prepare(root, rows, run_id="invalid")
            exclusions = pd.read_csv(root / "outputs/commute_structure/invalid/preparation/exclusions.csv")
            self.assertEqual(exclusions.city_id.tolist(), [rows.iloc[0].city_id])

    def test_tuned_size_model_offline_reload_target_units_and_sealed_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            experiment = prepare(root, rows)
            values = subset(experiment["x"], "size")
            train, valid = experiment["cohort"].iloc[:4], experiment["cohort"].iloc[4:]
            cv, _, _ = fold_splits(train, valid, experiment["settings"], 0, root / "splits")
            with patch.object(experiment_source, "RIDGE_GRID", {"model__alpha": [1.]}):
                fitted, parameters = tune("ridge", "size", values.loc[train.city_id], train.time_index,
                    experiment["settings"], cv, root / "splits")
            self.assertEqual(set(fitted.named_steps["features"].training_city_ids_), set(train.city_id))
            directory = root / "saved"
            save_commute_model(directory, "ridge", fitted, experiment["extraction"], "time_index", "size", dict(parameters=parameters))
            seal(directory)
            graph = root / rows.iloc[0].graph_path
            expected = fitted.predict(values.iloc[:1])[0]
            (root / "numbeo_traffic_index.csv").unlink()
            (root / "traffic_index.csv").unlink()
            answer = predict_commute_from_graph(graph, directory, "ridge")
            self.assertEqual(answer["target"], "time_index")
            self.assertEqual(answer["units"], "minutes")
            self.assertAlmostEqual(answer["prediction"], expected)
            script = "import json,sys;from atlus.commute_models import predict_commute_from_graph as p;print(json.dumps(p(sys.argv[1],sys.argv[2],'ridge')))"
            fresh = json.loads(subprocess.check_output([sys.executable, "-c", script, str(graph), str(directory)],
                text=True, env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))))
            self.assertEqual(answer, fresh)
            metadata = directory / "ridge.json"
            metadata.write_text(metadata.read_text().replace('"minutes"', '"hours"'))
            with self.assertRaisesRegex(ValueError, "Modified"):
                predict_commute_from_graph(graph, directory, "ridge")

    def test_matched_baseline_skill_reports_and_prediction_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            experiment = prepare(root, rows)
            parts = []
            for fold in range(3):
                mask = experiment["folds"].fold.eq(fold)
                train, valid = experiment["cohort"].loc[~mask], experiment["cohort"].loc[mask]
                for target in TARGETS:
                    for feature_set, name in COMPARISONS:
                        estimates = np.repeat(train[target].median(), len(valid)) if name == "median" else valid[target].to_numpy() + 1
                        parts.append(prediction_table(valid, estimates, target, feature_set, name, fold))
            predictions = pd.concat(parts, ignore_index=True)
            summary = make_reports(experiment, predictions)
            self.assertEqual(len(summary), 12)
            self.assertEqual(set(summary.cities), {6})
            median = summary[summary.model.eq("median")]
            np.testing.assert_allclose(median.pooled_oof_mae_skill, 0)
            self.assertAlmostEqual(mae_skill(6, 10), .4)
            self.assertIsNone(mae_skill(1, 0))
            paired = pd.read_csv(experiment["run"] / "reports/paired_fold_differences.csv")
            np.testing.assert_allclose(paired.full_minus_size_mae, 0)
            with self.assertRaisesRegex(ValueError, "OOF cohort"):
                make_reports(experiment, predictions.iloc[1:])
            bad = parts[0].copy()
            bad["actual"] += 1
            with self.assertRaisesRegex(ValueError, "targets"):
                check_task(bad, experiment["cohort"].loc[experiment["folds"].fold.eq(0)], "time_index", "baseline", "median", 0)

    def test_runner_routes_correct_training_targets_and_resumes_completed_tasks(self):
        """Real conventional fits/reports; instrument only the reused neural boundary."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            experiment = prepare(root, rows)
            calls = []
            real_estimator, real_save = experiment_source.estimator, experiment_source.save_commute_model
            def small(name, seed):
                model = real_estimator(name, seed)
                return model.set_params(model__n_estimators=5) if name == "extra_trees" else model
            def neural_boundary(x, y, settings, device, epochs, validation=None):
                expected = experiment["cohort"].set_index("city_id").loc[x.index, y.name]
                np.testing.assert_array_equal(y, expected)
                if validation is not None:
                    stop_x, stop_y = validation
                    expected_stop = experiment["cohort"].set_index("city_id").loc[stop_x.index, stop_y.name]
                    np.testing.assert_array_equal(stop_y, expected_stop)
                calls.append(dict(target=y.name, fit=set(x.index),
                                  stop=None if validation is None else set(validation[0].index)))
                fitted = DummyRegressor(strategy="median").fit(x, y)
                history = pd.DataFrame([dict(epoch=1, train_mae=1., inner_validation_mae=1.)])
                return fitted, history, 1
            def save_boundary(directory, name, fitted, extraction, target, feature_set, fit_info):
                if name == "mlp":
                    write_json(Path(directory) / "instrumented_neural_boundary.json", fit_info)
                else:
                    real_save(directory, name, fitted, extraction, target, feature_set, fit_info)
            with patch.object(experiment_source, "RIDGE_GRID", {"model__alpha": [1.]}), \
                 patch.object(experiment_source, "TREE_GRID", {"model__min_samples_leaf": [1], "model__max_depth": [3]}), \
                 patch.object(experiment_source, "estimator", side_effect=small), \
                 patch.object(experiment_source, "train_mlp", side_effect=neural_boundary), \
                 patch.object(experiment_source, "predict_mlp", side_effect=lambda fitted, x, device: fitted.predict(x)), \
                 patch.object(experiment_source, "save_commute_model", side_effect=save_boundary):
                summary, predictions = run_commute_experiment(experiment)
                self.assertEqual(len(predictions), 72)
                self.assertEqual(len(summary), 12)
                self.assertTrue((experiment["run"] / "reports/feature_importance.csv").is_file())
                for fold in range(3):
                    split = pd.read_csv(experiment["run"] / f"fold_{fold}/stopping_split.csv")
                    for position, target in enumerate(TARGETS):
                        call = calls[fold * 4 + position * 2]
                        self.assertEqual(call["target"], target)
                        self.assertEqual(call["fit"], set(split.loc[split.role.eq("fit"), "city_id"]))
                        self.assertEqual(call["stop"], set(split.loc[split.role.eq("early_stop"), "city_id"]))
                with patch.object(experiment_source, "train_mlp", side_effect=AssertionError("Retrained completed work")), \
                     patch.object(experiment_source, "tune", side_effect=AssertionError("Retuned completed work")):
                    run_commute_experiment(experiment)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for tiny complete neural fitting")
class NeuralCommuteChecks(unittest.TestCase):
    def test_tiny_full_experiment_final_models_and_resume(self):
        import torch
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            original_estimator = experiment_source.estimator
            def small(name, seed):
                model = original_estimator(name, seed)
                return model.set_params(model__n_estimators=5) if name == "extra_trees" else model
            with patch.object(experiment_source, "RIDGE_GRID", {"model__alpha": [1.]}), \
                 patch.object(experiment_source, "TREE_GRID", {"model__min_samples_leaf": [1], "model__max_depth": [3]}), \
                 patch.object(experiment_source, "estimator", side_effect=small):
                experiment = prepare(root, rows, run_id="tiny_neural")
                summary, predictions = run_commute_experiment(experiment)
                self.assertEqual(len(summary), 12)
                self.assertEqual(len(predictions), 72)
                with patch.object(experiment_source, "train_mlp", side_effect=AssertionError("Retrained sealed work")), \
                     patch.object(experiment_source, "tune", side_effect=AssertionError("Retuned sealed work")):
                    run_commute_experiment(experiment)
            for target in TARGETS:
                final = experiment["run"] / "final" / target / "full/mlp"
                value = predict_commute_from_graph(root / rows.iloc[0].graph_path, final, "mlp")
                self.assertEqual(value["target"], target)
                self.assertEqual(value["units"], TARGETS[target]["units"])


if __name__ == "__main__":
    unittest.main()
