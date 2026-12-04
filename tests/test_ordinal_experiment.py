"""Synthetic boundary, leakage, provenance and tiny end-to-end checks."""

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

from atlus.data import file_hash, write_json
from atlus.feature_models import FeaturePreprocessor
from atlus.graph_experiment import lock_json, make_folds, seal
from atlus.graph_statistics import FEATURE_NAMES, cached_features, feature_matrix
from atlus.ordinal_experiment import (aligned_features, compatible_previous, isolate,
    prediction_table, run_ordinal_experiment, start_ordinal_experiment)
from atlus.ordinal_models import (CLASS_NAMES, build_classifier, class_ids, classification_metrics,
    cumulative_probabilities_to_classes, cumulative_targets, label_cutpoints,
    predict_traffic_level_from_graph_features, validate_probabilities)
from test_feature_experiment import square


def fixture(root, count=30):
    (root / "roads").mkdir()
    (root / "processed").mkdir()
    write_json(root / "processed/metadata.json", {})
    rows, labels = [], []
    for i in range(count):
        city = f"city{i}__testland"
        relative = f"roads/{city}.graphml"
        square(root / relative, length=100+i*10, parallel=i % 2 == 0)
        rows.append(dict(city_id=city, city=f"City{i}", country="Testland", graph_path=relative,
            graph_sha256=file_hash(root / relative), traffic_index=50.+i*7, split_group=f"group{i}"))
        labels.append({"City":f"City{i}, Testland", "Traffic Index":50.+i*7, "graph_file":relative})
    pd.DataFrame(labels).to_csv(root / "traffic_index.csv", index=False)
    result = pd.DataFrame(rows).sort_values("city_id").reset_index(drop=True)
    result.to_csv(root / "processed/city_manifest.csv", index=False)
    return result


class OrdinalChecks(unittest.TestCase):
    def test_cutpoints_boundaries_tails_ties_and_training_only(self):
        train = np.arange(11.)
        cuts = label_cutpoints(train)
        np.testing.assert_allclose(cuts, [2, 4, 6, 8])
        np.testing.assert_array_equal(class_ids([-1e10,2,2,2.01,4,6,8,1e10], cuts), [0,0,0,1,1,2,3,4])
        validation = np.array([-1000., 100000.])
        class_ids(validation, cuts)
        np.testing.assert_array_equal(label_cutpoints(train), cuts)
        np.testing.assert_array_equal(label_cutpoints(train[::-1]), cuts)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            label_cutpoints([1]*20+[2])
        with self.assertRaisesRegex(ValueError, "finite"):
            label_cutpoints([1, np.nan])

    def test_encoding_probabilities_errors_and_fixed_metrics(self):
        np.testing.assert_array_equal(cumulative_targets([0,1,2,3,4]),
            [[0,0,0,0],[1,0,0,0],[1,1,0,0],[1,1,1,0],[1,1,1,1]])
        p = cumulative_probabilities_to_classes([[.9,.7,.4,.1]])
        np.testing.assert_allclose(p, [[.1,.2,.3,.3,.1]])
        with self.assertRaisesRegex(ValueError, "monotonic"):
            cumulative_probabilities_to_classes([[.1,.9,.2,.1]])
        with self.assertRaisesRegex(ValueError, "Invalid"):
            validate_probabilities([[1,1,1,1,1]])
        score = classification_metrics([0,4], [4,4])
        self.assertEqual(score["class_rank_mae"], 2)
        self.assertAlmostEqual(score["macro_f1"], (2/3)/5)
        self.assertIsNone(score["balanced_accuracy"])
        self.assertEqual([v["class_name"] for v in score["per_class"]], CLASS_NAMES)
        self.assertIsNone(classification_metrics([2,2],[2,2])["quadratic_kappa"])
        rows = pd.DataFrame(dict(city_id=["a","b"],city=["A","B"],country=["X","X"],split_group=["a","b"],traffic_index=[1,2]))
        table = prediction_table(rows, [0,4], None, "binned", 0, "cuts.json", [4,2])
        self.assertEqual(table.class_rank_error.tolist(), [-4,2])

    def test_allowlist_alignment_groups_and_training_preprocessing(self):
        rows = pd.DataFrame(dict(city_id=["b","a"], split_group=["g2","g1"], traffic_index=[10,20]))
        raw = pd.DataFrame([dict(city_id=c, **dict.fromkeys(FEATURE_NAMES, v)) for c,v in [("a",1.),("b",3.)]])
        raw = raw.assign(traffic_index=999, population=100000, world_lat=1, class_id=4, country="X")
        x = aligned_features(rows, raw)
        self.assertEqual(x.index.tolist(), ["b","a"])
        self.assertEqual(x.iloc[0,0], 3)
        self.assertEqual(list(x.columns), list(FEATURE_NAMES))
        with self.assertRaisesRegex(ValueError, "alignment"):
            aligned_features(rows, raw.iloc[:1])
        isolate(rows.iloc[:1], rows.iloc[1:])
        with self.assertRaisesRegex(ValueError, "isolation"):
            isolate(rows.iloc[:1], rows.iloc[1:].assign(split_group="g2"))
        prep = FeaturePreprocessor().fit(x.iloc[:1])
        before = prep.medians_.copy()
        prep.transform(x.iloc[1:]*1e6)
        np.testing.assert_array_equal(prep.medians_, before)
        self.assertEqual(prep.training_city_ids_, ["b"])
        with self.assertRaisesRegex(ValueError, "allowlisted"):
            prep.transform(x.assign(class_id=1))

    def test_old_predictions_exact_comparison_and_stale_cache_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            old = root / "old"
            old.mkdir()
            folds = make_folds(rows, 3)
            rows.to_csv(old / "comparison_manifest.csv", index=False)
            folds.to_csv(old / "folds.csv", index=False)
            write_json(old / "run.json", dict(manifest=rows.to_dict("records")))
            parts = []
            for f in range(3):
                block = rows[folds.fold.eq(f)].copy()
                block = block.assign(model="gnn", fold=f, actual_traffic_index=block.traffic_index,
                    predicted_traffic_index=123.)
                block["residual"] = block.actual_traffic_index-block.predicted_traffic_index
                block["absolute_error"] = block.residual.abs()
                directory = old / f"fold_{f}"
                directory.mkdir()
                block.to_csv(directory / "predictions.csv", index=False)
                seal(directory)
                parts.append(block)
            pd.concat(parts).to_csv(old / "oof_predictions.csv", index=False)
            _, predictions, info = compatible_previous(rows, old, 3, "graph_gnn", folds)
            self.assertTrue(info["direct_comparison"])
            self.assertEqual(len(predictions), len(rows))
            changed = rows.copy()
            changed.loc[0,"traffic_index"] += .001
            _, predictions, info = compatible_previous(changed, old, 3, "graph_gnn", folds)
            self.assertIsNone(predictions)
            self.assertEqual(info["status"], "incompatible")
            _, _, info = compatible_previous(rows.iloc[1:], old, 3, "graph_gnn")
            self.assertEqual(info["status"], "incompatible")
            graph = root / rows.iloc[0].graph_path
            cached_features(graph, root/"cache", rows.iloc[0].city_id, file_hash(graph), samples=2)
            with self.assertRaisesRegex(ValueError, "Stale"):
                cached_features(graph, root/"cache", rows.iloc[0].city_id, file_hash(graph), samples=3)
            lock_json(root/"run.json", {"code":"a"})
            with self.assertRaisesRegex(ValueError, "stale"):
                lock_json(root/"run.json", {"code":"b"})


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class NeuralChecks(unittest.TestCase):
    def test_monotonic_shared_score_forward_backward(self):
        import torch
        model = build_classifier("ordinal_mlp", 94)
        logits = model(torch.randn(8,94))
        q = logits.sigmoid()
        self.assertTrue(torch.all(q[:,1:] <= q[:,:-1]))
        p = cumulative_probabilities_to_classes(q.detach().numpy())
        np.testing.assert_allclose(p.sum(1), 1)
        logits.square().mean().backward()
        self.assertIsNotNone(model.raw_gaps.grad)

    def test_tiny_full_protocol_resume_integrity_and_offline_reload(self):
        import torch
        import atlus.ordinal_experiment as module
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            real_estimator = module.estimator
            def small(name, seed, parameters=None):
                model = real_estimator(name, seed, parameters)
                return model.set_params(model__n_estimators=5) if name == "extra_trees" else model
            with patch.object(module,"load_prepared_dataset",return_value=rows), \
                 patch.object(module,"GRIDS",dict(logistic={"C":[1.]},extra_trees={"min_samples_leaf":[2],"max_depth":[3]})), \
                 patch.object(module,"estimator",side_effect=small):
                experiment = start_ordinal_experiment(root, settings=dict(cv_folds=3,max_epochs=2,patience=1,centrality_samples=4),
                    previous_feature_run=None, previous_gnn_run=None, device="cpu")
                summary, predictions = run_ordinal_experiment(experiment)
                self.assertEqual(len(summary), 7)
                self.assertEqual(len(predictions), 30*7)
                for f in range(3):
                    directory = experiment["run"] / f"fold_{f}"
                    split = pd.read_csv(directory/"stopping_split.csv")
                    self.assertFalse(set(split[split.partition.eq("fit")].split_group) & set(split[split.partition.eq("stopping")].split_group))
                    cuts = json.loads((directory/"stopping_cutpoints.json").read_text())
                    self.assertEqual(set(cuts["training_city_ids"]), set(split[split.partition.eq("fit")].city_id))
                    for inner in directory.glob("inner_*_cutpoints.json"):
                        inner_cut = json.loads(inner.read_text())
                        assignments = pd.read_csv(directory/"inner_folds.csv")
                        inner_fold = int(inner.name.split("_")[1])
                        valid_ids = set(assignments[assignments.inner_fold.eq(inner_fold)].city_id)
                        self.assertFalse(valid_ids & set(inner_cut["training_city_ids"]))
                with patch.object(module,"train_classifier",side_effect=AssertionError("Retrained sealed work")):
                    second = start_ordinal_experiment(root, settings=dict(cv_folds=3,max_epochs=2,patience=1,centrality_samples=4),
                        previous_feature_run=None, previous_gnn_run=None, device="cpu")
                    run_ordinal_experiment(second)
                final = experiment["run"]/"final"
                graph = root/rows.iloc[0].graph_path
                (root/"traffic_index.csv").unlink()
                first = predict_traffic_level_from_graph_features(graph, final)
                code = "import json,sys; from atlus.ordinal_models import predict_traffic_level_from_graph_features as p; print(json.dumps(p(sys.argv[1],sys.argv[2])))"
                fresh = json.loads(subprocess.check_output([sys.executable,"-c",code,str(graph),str(final)], text=True,
                    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/"src"))))
                self.assertEqual(first, fresh)
                for name in module.CLASSIFIERS:
                    p = predict_traffic_level_from_graph_features(graph,final,name)
                    self.assertEqual(len(p["probabilities"]),5)
                weights=final/"ordinal_mlp_weights.pt"
                weights.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError,"artifact"):
                    predict_traffic_level_from_graph_features(graph, final)
                with self.assertRaisesRegex(ValueError,"Modified"):
                    run_ordinal_experiment(experiment)


if __name__ == "__main__":
    unittest.main()
