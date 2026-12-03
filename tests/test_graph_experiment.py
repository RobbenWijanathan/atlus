"""Synthetic checks for graph integrity, geographic evaluation, and offline reload."""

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

from atlus.data import file_hash
from atlus.graph_data import (GRAPH_FEATURES, NODE_FEATURES, GraphValidationError,
                              align_manifest, cached_arrays, graph_arrays)
from atlus.graph_experiment import DEFAULTS, inner_split, lock_json, make_folds, metrics

HAS_TORCH = all(importlib.util.find_spec(name) for name in ("torch", "torch_geometric"))


def road(path, length=100, reverse=False):
    graph = nx.MultiDiGraph(crs="EPSG:4326", city="Alpha, Testland", traffic_index=9999, population=9999)
    nodes = [("a", 106.0, -6.0), ("b", 106.001, -6.001), ("c", 106.002, -6.002)]
    edges = [("a", "b", 0, length, "primary"), ("a", "b", 1, length + 10, "primary_link"),
             ("b", "a", 0, length, "primary"), ("b", "c", 0, length + 20, None)]
    for node, x, y in nodes[::-1] if reverse else nodes:
        graph.add_node(node, x=x, y=y, traffic_index=1234, population=4567)
    for u, v, key, distance, highway in edges[::-1] if reverse else edges:
        attrs = dict(length=distance, actual_traffic_index=7654)
        if highway:
            attrs["highway"] = highway
        graph.add_edge(u, v, key=key, **attrs)
    nx.write_graphml(graph, path)
    return graph


class GraphChecks(unittest.TestCase):
    def test_directed_parallel_roads_units_and_deterministic_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.graphml", Path(tmp) / "b.graphml"
            road(a)
            road(b, reverse=True)
            first, second = graph_arrays(a), graph_arrays(b)
            for name in first:
                np.testing.assert_array_equal(first[name], second[name])
            self.assertEqual(first["edge_index"].shape, (2, 4))
            self.assertEqual(sum(np.all(first["edge_index"].T == [0, 1], axis=1)), 2)
            self.assertAlmostEqual(np.expm1(first["x"][1, NODE_FEATURES.index("incoming_length_mean_m")]), 105, places=3)
            self.assertAlmostEqual(np.expm1(first["stats"][GRAPH_FEATURES.index("directed_length_total_m")]), 430, places=3)
            # Absolute location and unrelated/target attributes cannot influence X.
            graph = nx.read_graphml(a, force_multigraph=True)
            graph.graph["population"] = 1e12
            for _, attrs in graph.nodes(data=True):
                attrs.update(x=float(attrs["x"]) + 1, traffic_index=1e9)
            nx.write_graphml(graph, b)
            shifted = graph_arrays(b)
            for name in first:
                np.testing.assert_array_equal(first[name], shifted[name])

    def test_invalid_attributes_and_stale_cache_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "alpha.graphml"
            graph = road(path)
            digest = file_hash(path)
            cached_arrays(path, root / "cache", "alpha", digest)
            cached_arrays(path, root / "cache", "alpha", digest)
            meta = root / "cache/alpha.json"
            values = json.loads(meta.read_text())
            values["config"]["schema"]["version"] = "wrong"
            meta.write_text(json.dumps(values))
            with self.assertRaisesRegex(ValueError, "Stale"):
                cached_arrays(path, root / "cache", "alpha", digest)
            graph["a"]["b"][0]["length"] = "N/A"
            nx.write_graphml(graph, path)
            with self.assertRaisesRegex(GraphValidationError, "length"):
                graph_arrays(path)
            with self.assertRaisesRegex(ValueError, "changed"):
                cached_arrays(path, root / "cache", "alpha", digest)

    def test_city_alignment_groups_and_run_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = pd.DataFrame(dict(City=["B, Testland", "A, Testland"],
                                      **{"Traffic Index": [20, 10]}, graph_file=["b.graphml", "a.graphml"]))
            table.to_csv(root / "traffic_index.csv", index=False)
            prepared = pd.DataFrame(dict(city_id=["a__testland", "b__testland"], city=["A", "B"], country="Testland",
                graph_path=["a.graphml", "b.graphml"], graph_sha256=["a", "b"], traffic_index=[10, 20], split_group=["a", "b"]))
            self.assertEqual(align_manifest(root, prepared).traffic_index.tolist(), [10, 20])
            table.loc[0, "Traffic Index"] = 99
            table.to_csv(root / "traffic_index.csv", index=False)
            with self.assertRaisesRegex(ValueError, "disagree"):
                align_manifest(root, prepared)
            cohort = pd.DataFrame(dict(city_id=list("abcdefgh"), split_group=list("aabbccdd")))
            folds = make_folds(cohort, 3)
            self.assertEqual(folds.groupby("split_group").fold.nunique().max(), 1)
            train = cohort.loc[folds.fold.ne(0)]
            fit, stop = inner_split(train, 42, 0.3)
            self.assertFalse(set(fit.split_group) & set(stop.split_group))
            self.assertEqual(set(fit.city_id) | set(stop.city_id), set(train.city_id))
            lock_json(root / "run.json", {"setting": 1})
            with self.assertRaisesRegex(ValueError, "stale"):
                lock_json(root / "run.json", {"setting": 2})
            self.assertLess(metrics([1, 2], [10, 10])["r2"], 0)


@unittest.skipUnless(HAS_TORCH, "Requires torch and torch_geometric; run these checks in Colab too")
class TorchChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.previous_threads)

    def test_training_scaling_and_offline_saved_reload(self):
        import torch
        from torch_geometric.data import Batch
        from atlus.graph_model import (GraphRegressor, as_data, fit_normalizers, predict_traffic_index_from_graph,
                                      save_model, set_seed)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            for name, length in [("train", 100), ("validation", 10000)]:
                path = root / f"{name}.graphml"
                road(path, length)
                cached_arrays(path, cache, name, file_hash(path))
            train = pd.DataFrame(dict(city_id=["train"], traffic_index=[100.0]))
            norms = fit_normalizers(train, cache)
            self.assertEqual(norms["fitted_city_ids"], ["train"])
            with np.load(cache / "train.npz") as arrays:
                np.testing.assert_allclose(norms["node_mean"], arrays["x"].mean(axis=0), atol=1e-6)
            set_seed(42)
            model = GraphRegressor().eval()
            with torch.inference_mode():
                original = model(Batch.from_data_list([as_data(graph_arrays(root / "validation.graphml"), norms)])).item()
            original = original * norms["target_scale"] + norms["target_mean"]
            save_model(model, norms, DEFAULTS, root / "model")
            first = predict_traffic_index_from_graph(root / "validation.graphml", root / "model")
            second = float(subprocess.check_output([sys.executable, "-c",
                "import sys; from atlus.graph_model import predict_traffic_index_from_graph as p; print(p(sys.argv[1],sys.argv[2]))",
                str(root / "validation.graphml"), str(root / "model")], text=True,
                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))).strip())
            self.assertAlmostEqual(original, first, places=7)
            self.assertAlmostEqual(first, second, places=7)
            self.assertIsInstance(first, float)
            (root / "model/weights.pt").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "weights"):
                predict_traffic_index_from_graph(root / "validation.graphml", root / "model")

    def test_tiny_complete_experiment_resume_and_shared_oof_cohort(self):
        from atlus.graph_experiment import run_experiment, start_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "roads").mkdir()
            (root / "processed").mkdir()
            (root / "processed/metadata.json").write_text("{}")
            records, labels = [], []
            for i in range(6):
                identifier = f"city{i}__testland"
                relative = f"roads/{identifier}.graphml"
                road(root / relative, 100 + i * 30)
                records.append(dict(city_id=identifier, city=f"City{i}", country="Testland", graph_path=relative,
                                    graph_sha256=file_hash(root / relative), traffic_index=100 + i * 10,
                                    split_group=f"group{i // 2}"))
                labels.append({"City": f"City{i}, Testland", "Traffic Index": 100 + i * 10, "graph_file": relative})
            pd.DataFrame(labels).to_csv(root / "traffic_index.csv", index=False)
            settings = dict(max_epochs=2, patience=1, hidden=4, cv_folds=3)
            with patch("atlus.graph_experiment.load_prepared_dataset", return_value=pd.DataFrame(records)):
                experiment = start_experiment(root, settings=settings, device="cpu")
                summary, predictions = run_experiment(experiment)
                self.assertEqual(len(predictions), 24)
                self.assertEqual(set(summary.cities), {6})
                self.assertFalse(predictions.duplicated(["city_id", "model"]).any())
                # A resume must reuse trained folds, never call the training function.
                with patch("atlus.graph_model.train_model", side_effect=AssertionError("Unexpected training on resume")):
                    repeated, predictions_again = run_experiment(experiment)
                np.testing.assert_allclose(summary.mae_mean, repeated.mae_mean)
                np.testing.assert_allclose(predictions.residual, predictions_again.residual)


if __name__ == "__main__":
    unittest.main()
