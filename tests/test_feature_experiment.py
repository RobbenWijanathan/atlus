"""Known small graphs and a tiny end-to-end fit; no real city training."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd

from atlus.data import file_hash, write_json
from atlus.feature_models import FeaturePreprocessor, predict_traffic_index_from_graph_features
from atlus.feature_experiment import (check_predictions, previous_gnn, run_feature_experiment,
                                     start_feature_experiment, validate_folds)
from atlus.graph_experiment import make_folds, prediction_table
from atlus.graph_statistics import (FEATURE_NAMES, accessibility, cached_features, extract_graph_features,
                                   feature_matrix, routing_graph)


def square(path, length=100, parallel=False, reverse_order=False):
    graph = nx.MultiDiGraph(crs="EPSG:4326", city="Example, Testland", population="999999", traffic_index=99999)
    nodes = [("a", 106, -6), ("b", 106.001, -6), ("c", 106.001, -6.001), ("d", 106, -6.001)]
    for node, x, y in nodes[::-1] if reverse_order else nodes:
        graph.add_node(node, x=x, y=y, traffic_index=777, population=123)
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]
    for number, (u, v) in list(enumerate(edges))[::-1] if reverse_order else enumerate(edges):
        for start, end in [(u, v), (v, u)]:
            graph.add_edge(start, end, key=0, osmid=str(number), highway="primary", length=length, oneway=False)
    if parallel:
        graph.add_edge("a", "b", key=1, osmid="1000", highway="secondary", length=length + 20, oneway=True)
    nx.write_graphml(graph, path)
    return graph


def experiment_fixture(root):
    (root / "roads").mkdir()
    (root / "processed").mkdir()
    write_json(root / "processed/metadata.json", {})
    records, labels = [], []
    for i in range(6):
        city_id = f"city{i}__testland"
        relative = f"roads/{city_id}.graphml"
        square(root / relative, 100 + i * 20, parallel=i % 2 == 0)
        records.append(dict(city_id=city_id, city=f"City{i}", country="Testland", graph_path=relative,
            graph_sha256=file_hash(root / relative), traffic_index=100.0 + i * 10, split_group=f"group{i // 2}"))
        labels.append({"City": f"City{i}, Testland", "Traffic Index": 100 + i * 10, "graph_file": relative})
    pd.DataFrame(labels).to_csv(root / "traffic_index.csv", index=False)
    return pd.DataFrame(records)


def previous_fixture(directory, manifest):
    directory.mkdir()
    manifest.to_csv(directory / "comparison_manifest.csv", index=False)
    write_json(directory / "run.json", dict(manifest=manifest.to_dict("records")))
    folds = make_folds(manifest, 3)
    folds.to_csv(directory / "folds.csv", index=False)
    parts = []
    for fold in range(3):
        rows = manifest.loc[folds.fold.eq(fold)]
        parts.append(prediction_table(rows, np.repeat(120.0, len(rows)), "gnn", fold))
    pd.concat(parts).to_csv(directory / "oof_predictions.csv", index=False)
    return folds


class FeatureChecks(unittest.TestCase):
    def test_physical_roads_clustering_cycles_and_spacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "square.graphml"
            square(path)
            digest = file_hash(path)
            f, audit = extract_graph_features(path, samples=4)
            self.assertEqual(len(f), 47)
            self.assertEqual(f["physical_segment_count"], 4)
            self.assertEqual(audit["directed_edges"], 8)
            self.assertAlmostEqual(f["physical_length_km"], .4)
            self.assertEqual(f["average_clustering"], 0)
            self.assertEqual(f["cycle_rank_per_node"], .25)
            self.assertIsNone(f["nearest_junction_mean_m"])
            self.assertEqual(f["oneway_fraction"], 0)
            self.assertEqual(file_hash(path), digest)
            square(path, parallel=True)
            f, _ = extract_graph_features(path, samples=4)
            self.assertEqual(f["physical_segment_count"], 5)
            self.assertAlmostEqual(f["physical_length_km"], .52)
            self.assertEqual(f["junction_count"], 2)
            self.assertGreater(f["nearest_junction_mean_m"], 100)
            self.assertLess(f["nearest_junction_mean_m"], 120)
            self.assertAlmostEqual(f["oneway_fraction"], .2)

    def test_disconnected_weighted_accessibility_and_parallel_routing(self):
        graph = nx.MultiDiGraph()
        graph.add_nodes_from(["a", "b", "c"])
        graph.add_edge("a", "b", length=100)
        graph.add_edge("a", "b", length=200)
        route = routing_graph(graph)
        self.assertEqual(route["a"]["b"]["length"], 100)
        f, meta = accessibility(route, samples=3, seed=42)
        self.assertAlmostEqual(f["sampled_in_reachability_mean"], 1 / 6)
        self.assertAlmostEqual(f["sampled_in_harmonic_mean"], 1 / 600)
        self.assertAlmostEqual(f["sampled_in_closeness_mean"], 1 / 600)
        self.assertEqual(f["sampled_reachable_path_mean_m"], 100)
        self.assertEqual(meta["reachable_sample_pairs"], 1)
        self.assertEqual(meta["eligible_sample_pairs"], 6)

    def test_deterministic_sampling_target_exclusion_and_stale_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a.graphml", root / "b.graphml"
            square(a, parallel=True)
            square(b, parallel=True, reverse_order=True)
            first, first_audit = extract_graph_features(a, samples=2)
            second, second_audit = extract_graph_features(b, samples=2)
            np.testing.assert_allclose(list(first.values()), list(second.values()), rtol=1e-10)
            self.assertEqual(first_audit["sampling"], second_audit["sampling"])
            graph = nx.read_graphml(a, force_multigraph=True)
            graph.graph.update(traffic_index=1, population=1, country="Otherland")
            for _, attrs in graph.nodes(data=True):
                attrs.update(population=999999, Traffic_Index=42)
            nx.write_graphml(graph, b)
            changed, _ = extract_graph_features(b, samples=2)
            self.assertEqual(first, changed)
            table = pd.DataFrame([dict(city_id="example", traffic_index=999, population=1e12, **first)])
            self.assertEqual(tuple(feature_matrix(table).columns), FEATURE_NAMES)
            digest = file_hash(a)
            cached_features(a, root / "cache", "example", digest, samples=2)
            with self.assertRaisesRegex(ValueError, "Stale"):
                cached_features(a, root / "cache", "example", digest, samples=3)
            with self.assertRaisesRegex(ValueError, "Changed"):
                cached_features(b, root / "cache", "example", digest, samples=2)

    def test_training_only_preprocessing_and_fixed_all_missing_columns(self):
        train = pd.DataFrame(1.0, index=["train_a", "train_b"], columns=FEATURE_NAMES)
        train.loc["train_b", "node_count"] = 3
        train["nearest_junction_mean_m"] = np.nan
        preprocessing = FeaturePreprocessor().fit(train)
        self.assertEqual(preprocessing.training_city_ids_, ["train_a", "train_b"])
        self.assertAlmostEqual(preprocessing.medians_[0], (np.log1p(1) + np.log1p(3)) / 2)
        validation = pd.DataFrame(1e6, index=["validation"], columns=FEATURE_NAMES)
        transformed = preprocessing.transform(validation)
        self.assertEqual(transformed.shape, (1, 94))
        column = FEATURE_NAMES.index("nearest_junction_mean_m")
        self.assertEqual(transformed[0, column], 0)
        self.assertEqual(transformed[0, 47 + column], 0)
        with self.assertRaisesRegex(ValueError, "allowlisted"):
            preprocessing.transform(train.assign(traffic_index=1))
        with self.assertRaisesRegex(ValueError, "allowlisted"):
            preprocessing.transform(train[train.columns[::-1]])

    def test_previous_fold_and_prediction_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = experiment_fixture(root)
            old = root / "previous"
            previous_fixture(old, manifest)
            folds, predictions, info = previous_gnn(manifest, old, 3)
            self.assertTrue(info["direct_comparison"])
            self.assertEqual(len(predictions), 6)
            check_predictions(predictions, manifest, folds, ["gnn"])
            bad = folds.copy()
            bad.loc[0, "fold"] = (bad.loc[0, "fold"] + 1) % 3
            with self.assertRaisesRegex(ValueError, "Geographic"):
                validate_folds(manifest, bad)
            manifest.loc[0, "graph_sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "changed"):
                previous_gnn(manifest, old, 3)

    def test_exclusions_disable_direct_historical_comparison(self):
        import atlus.feature_experiment as module
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = experiment_fixture(root)
            old = root / "previous"
            previous_fixture(old, manifest)
            def feature_stub(path, cache, city_id, graph_hash, **kwargs):
                if city_id == manifest.iloc[0].city_id:
                    from atlus.graph_data import GraphValidationError
                    raise GraphValidationError("Invalid geometry in synthetic fixture")
                return dict.fromkeys(FEATURE_NAMES, 1.0), {}
            with patch.object(module, "load_prepared_dataset", return_value=manifest), \
                 patch.object(module, "cached_features", side_effect=feature_stub):
                experiment = start_feature_experiment(root, settings=dict(cv_folds=3), previous_gnn_run=old, device="cpu")
            self.assertEqual(len(experiment["cohort"]), 5)
            self.assertIsNone(experiment["previous_predictions"])
            report = json.loads((experiment["run"] / "previous_gnn.json").read_text())
            self.assertFalse(report["direct_comparison"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for the tiny neural fit/reload")
class NeuralFeatureChecks(unittest.TestCase):
    def test_tiny_end_to_end_resume_offline_reload_and_exclusion_comparison(self):
        import torch
        import atlus.feature_experiment as module
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = experiment_fixture(root)
            old = root / "previous"
            previous_fixture(old, manifest)
            real_estimator = module.estimator
            def small_estimator(name, seed):
                result = real_estimator(name, seed)
                return result.set_params(model__n_estimators=8) if name == "extra_trees" else result
            with patch.object(module, "load_prepared_dataset", return_value=manifest), \
                 patch.object(module, "TREE_GRID", {"model__min_samples_leaf": [2], "model__max_depth": [3]}), \
                 patch.object(module, "estimator", side_effect=small_estimator):
                experiment = start_feature_experiment(root, settings=dict(cv_folds=3, max_epochs=2, patience=1,
                    centrality_samples=4, importance_repeats=1), previous_gnn_run=old, device="cpu")
                summary, predictions = run_feature_experiment(experiment)
                self.assertEqual(set(summary.cities), {6})
                self.assertEqual(len(predictions), 36)  # Five new models plus validated historical GNN.
                with patch.object(module, "train_mlp", side_effect=AssertionError("Retrained completed folds")), \
                     patch.object(module, "tune_estimator", side_effect=AssertionError("Retuned completed folds")):
                    again, _ = run_feature_experiment(experiment)
                np.testing.assert_allclose(summary.mae_mean, again.mae_mean)
                model_dir = experiment["run"] / "final"
                graph_path = root / manifest.iloc[0].graph_path
                # Deleting the label file proves inference has no dependency on it.
                (root / "traffic_index.csv").unlink()
                first = predict_traffic_index_from_graph_features(graph_path, model_dir)
                reloaded = float(subprocess.check_output([sys.executable, "-c",
                    "import sys; from atlus.feature_models import predict_traffic_index_from_graph_features as p; print(p(sys.argv[1],sys.argv[2]))",
                    str(graph_path), str(model_dir)], text=True,
                    env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))).strip())
                self.assertAlmostEqual(first, reloaded, places=6)
                for name in ["ridge", "extra_trees", "mean", "median"]:
                    self.assertTrue(np.isfinite(predict_traffic_index_from_graph_features(graph_path, model_dir, name)))
                artifact = model_dir / "mlp_weights.pt"
                artifact.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "artifact"):
                    predict_traffic_index_from_graph_features(graph_path, model_dir)


if __name__ == "__main__":
    unittest.main()
