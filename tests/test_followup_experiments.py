"""Synthetic checks for 05-08: observed tags, training isolation, full matrices and inference."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

import atlus.followup_experiment as runner
import atlus.followup_models as models
from atlus.commute_models import COMPARISONS, TARGETS
from atlus.commute_experiment import prediction_table
from atlus.data import file_hash, write_json
from atlus.feature_experiment import packages
from atlus.followup_models import RoadPreprocessor, predict_graph
from atlus.followup_reports import compatible_run, consolidate, make_reports, validate_predictions
from atlus.graph_experiment import seal
from atlus.graph_statistics import FEATURE_NAMES, feature_schema
from atlus.road_attributes import extract_attributes, eligible_families, scalar_tag
from test_commute_experiment import fixture as original_fixture


def fixture(root, attributes=True):
    rows = original_fixture(root)
    for index, row in rows.iterrows():
        path = root / row.graph_path
        graph = nx.read_graphml(path, force_multigraph=True)
        graph.graph["city"] = row.city + ", Testland"
        if attributes:
            for _, _, data in graph.edges(data=True):
                data.update(lanes="2", maxspeed="30 mph")
        nx.write_graphml(graph, path)
        rows.loc[index, "graph_sha256"] = file_hash(path)
    rows.to_csv(root / "processed/city_manifest.csv", index=False)
    return rows


def start(root, rows, number, **kwargs):
    with patch.object(runner, "load_prepared_dataset", return_value=rows):
        return runner.start_followup(root, number, settings=dict(cv_folds=3, centrality_samples=4,
            max_epochs=2, patience=1, importance_repeats=1), expected_cities=6, expected_groups=3, **kwargs)


def fast_models():
    stack = ExitStack()
    real = models.estimator
    def small(name, seed):
        value = real(name, seed)
        return value.set_params(model__n_estimators=5) if name != "ridge" else value
    stack.enter_context(patch.object(models, "estimator", side_effect=small))
    grids = dict(RIDGE_GRID={"model__alpha": [1.]}, TREE_GRID={"model__min_samples_leaf": [1], "model__max_depth": [3]},
                 BOOST_GRID={"model__learning_rate": [.1], "model__max_depth": [2], "model__min_samples_leaf": [1]})
    stack.enter_context(patch.multiple(models, **grids))
    stack.enter_context(patch.multiple(runner, **grids))
    return stack


def old04(root, experiment):
    run = root / "outputs/commute_structure/old_complete"
    prep = run / "preparation"
    prep.mkdir(parents=True)
    rows, folds = experiment["cohort"], experiment["folds"]
    rows.to_csv(prep / "aligned_targets.csv", index=False)
    folds.to_csv(prep / "folds.csv", index=False)
    write_json(prep / "feature_schema.json", feature_schema())
    seal(prep)
    write_json(run / "run.json", dict(cohort=rows.to_dict("records"), settings=experiment["settings"], packages=packages()))
    tables = []
    for fold in folds.fold.unique():
        valid, train = rows.loc[folds.fold.eq(fold)], rows.loc[folds.fold.ne(fold)]
        for target in TARGETS:
            for features, model in COMPARISONS:
                estimates = np.repeat(train[target].median(), len(valid)) if model == "median" else valid[target].to_numpy() + 1
                table = prediction_table(valid, estimates, target, features, model, int(fold))
                task = run / f"fold_{fold}" / target / features / model
                task.mkdir(parents=True)
                table.to_csv(task / "predictions.csv", index=False)
                seal(task)
                tables.append(table)
    report = run / "reports"
    report.mkdir()
    pd.concat(tables).to_csv(report / "oof_predictions.csv", index=False)
    seal(report)
    return run


class FollowupChecks(unittest.TestCase):
    def test_constant_targets_keep_undefined_skill_and_r2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            experiment = start(root, fixture(root), "06")
            experiment["cohort"] = experiment["cohort"].assign(time_index=20., traffic_index=100.)
            specs, tables = runner.declarations(experiment, []), []
            for fold in experiment["folds"].fold.unique():
                ids = experiment["folds"].loc[experiment["folds"].fold.eq(fold), "city_id"]
                valid = experiment["cohort"].set_index("city_id").loc[ids].reset_index()
                for target in TARGETS:
                    for spec in specs:
                        predicted = valid[target].to_numpy() + (spec["model"] != "median")
                        tables.append(prediction_table(valid, predicted, target, spec["feature_set"], spec["model"], int(fold)))
            summary = make_reports(experiment, pd.concat(tables), specs)
            self.assertTrue(summary.pooled_oof_mae_skill.isna().all())
            self.assertTrue(summary.pooled_oof_r2.isna().all())
            paired = pd.read_csv(experiment["run"] / "reports/paired_fold_differences.csv")
            self.assertTrue(paired.skill_difference.isna().all())

    def test_observed_tag_units_ambiguity_and_physical_pairing(self):
        self.assertAlmostEqual(scalar_tag("30 mph", True), 48.28032)
        self.assertEqual(scalar_tag("['2', '2']"), 2)
        for bad in ["2;3", "['2','3']", "signals", "-1", "0", True, None, "2.5"]:
            self.assertIsNone(scalar_tag(bad))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            path = root / rows.iloc[0].graph_path
            result = extract_attributes(path, rows.iloc[0].city_id)
            self.assertEqual(result["features"]["lanes_coverage"], 1.)
            self.assertAlmostEqual(result["features"]["mean_nominal_speed_kmh"], 48.28032)
            self.assertAlmostEqual(result["features"]["known_lane_km"], 2 * result["audit"]["physical_length_km"])
            self.assertLess(result["audit"]["physical_segments"], result["audit"]["directed_edges"])
            graph = nx.read_graphml(path, force_multigraph=True)
            for _, _, data in graph.edges(data=True):
                data["maxspeed"] = "50;70"
            nx.write_graphml(graph, path)
            result = extract_attributes(path, rows.iloc[0].city_id)
            self.assertEqual(result["features"]["speed_coverage"], 0.)
            self.assertIsNone(result["features"]["mean_nominal_speed_kmh"])

    def test_training_only_attribute_activation_and_allowlist(self):
        train = pd.DataFrame([dict.fromkeys(FEATURE_NAMES, 1.) for _ in range(4)], index=list("abcd"))
        train["lanes_coverage"], train["mean_lanes"], train["known_lane_km"] = 0., np.nan, np.nan
        preprocessing = RoadPreprocessor(tuple(train.columns)).fit(train)
        means = preprocessing.scaler_.mean_.copy()
        valid = train.iloc[:1].copy()
        valid.loc[:, ["lanes_coverage", "mean_lanes", "known_lane_km"]] = [1., 10., 999.]
        transformed = preprocessing.transform(valid)
        np.testing.assert_allclose(transformed[0, 47:50], 0)
        np.testing.assert_allclose(transformed[0, 97:100], 0)
        np.testing.assert_array_equal(preprocessing.scaler_.mean_, means)
        with self.assertRaises(ValueError):
            RoadPreprocessor(tuple(train.assign(time_index=1).columns)).fit(train.assign(time_index=1))
        decisions, columns = eligible_families(pd.DataFrame(dict(lanes_coverage=[0]*6, speed_coverage=[0]*6)))
        self.assertEqual(columns, [])
        self.assertTrue(all(not d["active"] for d in decisions))

    def test_06_complete_classical_run_resume_blend_and_offline_reload(self):
        with tempfile.TemporaryDirectory() as tmp, fast_models():
            root = Path(tmp)
            rows = fixture(root)
            experiment = start(root, rows, "06", run_id="classical")
            old = old04(root, experiment)
            hashes = {str(p): file_hash(p) for p in old.rglob("*") if p.is_file()}
            summary, predictions = runner.run_followup(experiment)
            self.assertEqual(len(summary), 12)
            self.assertEqual(len(predictions), 72)
            self.assertEqual(set(summary.cities), {6})
            part = predictions[predictions.target.eq("time_index")]
            for fold in range(3):
                location = experiment["run"] / f"fold_{fold}/time_index/blend_ridge_et"
                members, _ = models.load_model(location, runner.implementation_hash())
                valid_ids = experiment["folds"].loc[experiment["folds"].fold.eq(fold), "city_id"]
                expected = (members[0].predict(experiment["x"].loc[valid_ids]) + members[1].predict(experiment["x"].loc[valid_ids])) / 2
                actual = part[part.model.eq("blend_ridge_et") & part.fold.eq(fold)].set_index("city_id").loc[valid_ids].predicted
                np.testing.assert_allclose(actual, expected)
            with patch.object(runner, "fit_comparison", side_effect=AssertionError("Retrained sealed task")):
                runner.run_followup(experiment)
            graph = root / rows.iloc[0].graph_path
            model = experiment["run"] / "final/time_index/blend_ridge_et"
            (root / "numbeo_traffic_index.csv").unlink()
            value = predict_graph(graph, model)
            self.assertEqual(value["units"], "minutes")
            self.assertEqual(hashes, {str(p): file_hash(p) for p in old.rglob("*") if p.is_file()})
            script = "import json,sys;from atlus.followup_models import predict_graph;print(json.dumps(predict_graph(sys.argv[1],sys.argv[2])))"
            # No test-patched estimator factory is needed for saved-model inference.
            result = json.loads(subprocess.check_output([sys.executable, "-c", script, str(graph), str(model)], text=True,
                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))))
            self.assertEqual(value, result)

    def test_04_compatibility_rejects_changed_cohorts_and_incomplete_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            experiment = start(root, rows, "05")
            old = old04(root, experiment)
            self.assertEqual(len(compatible_run(experiment, old)), 72)
            modified = dict(experiment, cohort=experiment["cohort"].iloc[1:])
            with self.assertRaisesRegex(ValueError, "cohort"):
                compatible_run(modified, old)
            file = old / "fold_0/time_index/full/ridge/predictions.csv"
            file.write_text(file.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "Modified"):
                compatible_run(experiment, old)

    def test_audit_missing04_attributes_skip_and_source_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root, attributes=False)
            hashes = {str(p): file_hash(p) for p in root.rglob("*") if p.is_file()}
            experiment = start(root, rows, "05")
            report = runner.run_followup(experiment)
            self.assertTrue((report / "validation_range_flags.csv").exists())
            self.assertIn("unavailable", (report / "interpretation.md").read_text())
            frame, columns = runner.prepare_attributes(experiment)
            self.assertEqual(columns, [])
            specs = runner.declarations(dict(experiment, experiment_id="07"), columns)
            self.assertTrue(all(s["feature_set"] == "original" for s in specs))
            self.assertEqual(hashes, {name: file_hash(name) for name in hashes})
            with patch.object(runner, "load_prepared_dataset", return_value=rows):
                with self.assertRaisesRegex(ValueError, "stale"):
                    runner.start_followup(root, "05", settings=dict(cv_folds=3), expected_cities=6, expected_groups=3,
                                          run_id=experiment["run"].name)

    def test_07_and_08_route_targets_presets_and_all_fixed_ensemble_seeds(self):
        with tempfile.TemporaryDirectory() as tmp, fast_models():
            root = Path(tmp)
            rows = fixture(root)
            calls = []
            def boundary(x, y, settings, config, seed=42, device="cpu", epochs=None, validation=None):
                expected = pd.Series({r.city_id: 20.+i if y.name == "time_index" else r.traffic_index for i, r in rows.iterrows()})
                np.testing.assert_array_equal(y, expected.loc[x.index])
                if validation is not None:
                    self.assertFalse(set(x.index) & set(validation[0].index))
                calls.append(dict(seed=seed, target=y.name, columns=tuple(x.columns), inner=validation is not None))
                fitted = DummyRegressor(strategy="median").fit(x, y)
                history = pd.DataFrame([dict(epoch=1, train_objective=0., inner_validation_mae=1.)])
                return fitted, history, 1
            presets = {k: models.NEURAL_CONFIGS[k] for k in ("reference", "small16")}
            with patch.object(runner, "train_network", side_effect=boundary), \
                 patch.object(runner, "NEURAL_CONFIGS", presets):
                for number, count in [("07", 5), ("08", 5)]:
                    experiment = start(root, rows, number)
                    summary, predictions = runner.run_followup(experiment)
                    self.assertEqual(len(summary), 2 * count)
                    self.assertEqual(len(predictions), 6 * 2 * count)
                    for fold in range(3):
                        split = pd.read_csv(experiment["run"] / f"fold_{fold}/stopping_split.csv")
                        self.assertEqual(split.groupby("split_group").role.nunique().max(), 1)
                    with patch.object(runner, "fit_comparison", side_effect=AssertionError("Retrained sealed work")):
                        runner.run_followup(experiment)
            self.assertEqual({c["seed"] for c in calls}, {42,43,44})
            self.assertTrue(any(len(c["columns"]) > 47 for c in calls))
            self.assertEqual({c["target"] for c in calls}, set(TARGETS))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for actual neural fit/reload")
class NeuralChecks(unittest.TestCase):
    def test_tiny_neural_model_and_three_member_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            experiment = start(root, rows, "08")
            members = []
            for seed in models.ENSEMBLE_SEEDS:
                fitted, _, _ = models.train_network(experiment["x"], experiment["cohort"].time_index,
                    experiment["settings"], models.NEURAL_CONFIGS["reference"], seed=seed, epochs=1)
                members.append(fitted)
            directory = root / "saved"
            models.save_model(directory, members, "time_index", FEATURE_NAMES, experiment["extraction"], {}, runner.implementation_hash())
            seal(directory)
            expected = np.mean([models.predict_fitted(m, experiment["x"].iloc[:1]) for m in members])
            value = predict_graph(root / rows.iloc[0].graph_path, directory)
            self.assertAlmostEqual(value["prediction"], expected, places=5)


if __name__ == "__main__":
    unittest.main()
