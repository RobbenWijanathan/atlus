"""Small synthetic checks; no pretrained download or full dataset training."""

import contextlib
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from atlus.city_context import (ID, LENGTH, DENSITY, NUMERIC_FEATURES, checked_join,
                               choose_context_candidate, numeric_inputs, plausibility_flags)
from atlus.context_experiment import (IMAGE_FEATURES, FEATURE_ORDER, aligned_data,
    feature_matrix, fit_context_models, followup_test, lock_config, make_estimator,
    make_protocol, packages, seal_files, union_groups, verify_seal)
from atlus.context_experiment import load_validated_image_cache
from atlus.data import file_hash, manifest_fingerprint, write_json
from atlus.features import cnn_config


def fixture():
    rng = np.random.default_rng(10)
    cities = [f"city_{i:02}" for i in range(24)]
    cohort = pd.DataFrame(dict(city_id=cities, city=cities, country="Example",
        ghsl_urban_centre_id=[str(i) for i in range(24)], split_group=cities,
        population=np.arange(24) * 10000 + 100000, urban_area_km2=50.,
        population_density_people_per_km2=(np.arange(24) * 10000 + 100000) / 50,
        road_density_km_per_km2=5., traffic_index=rng.uniform(50, 250, 24)))
    assignments = pd.DataFrame(dict(city_id=cities, split_group=cities,
        partition=["development"] * 18 + ["test"] * 6,
        original_partition=["development"] * 18 + ["test"] * 6,
        fold=[i % 3 for i in range(18)] + [-1] * 6))
    image = pd.DataFrame(rng.normal(size=(24, 512)), index=pd.Index(cities, name="city_id"), columns=IMAGE_FEATURES)
    return cohort, assignments, image


class ContextChecks(unittest.TestCase):
    def test_ambiguous_names_never_choose_first(self):
        candidates = [dict(ghsl_urban_centre_id=str(i), name_match=True, location_match=True) for i in [1, 2]]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            choose_context_candidate(candidates)
        selected = choose_context_candidate(candidates, dict(ghsl_urban_centre_id="2", evidence="Reviewed polygon and country"))
        self.assertEqual(selected["ghsl_urban_centre_id"], "2")
        candidates[1]["location_match"] = False
        with self.assertRaisesRegex(ValueError, "geographic"):
            choose_context_candidate(candidates, dict(ghsl_urban_centre_id="2", evidence="Name alone is insufficient"))
        with self.assertRaisesRegex(ValueError, "evidence"):
            choose_context_candidate(candidates, dict(ghsl_urban_centre_id="1"))

    def test_theme_join_cardinality_and_units(self):
        general = pd.DataFrame({ID: ["1", "2"], "population": [100000, 50000]})
        infrastructure = pd.DataFrame({ID: ["2", "1"], LENGTH: [50000, 100000], DENSITY: [.005, .005]})
        with tempfile.TemporaryDirectory() as directory:
            joined = checked_join(general, infrastructure, directory)
            self.assertEqual(len(joined), 2)
            self.assertEqual(joined.loc[joined[ID] == "1", LENGTH].item(), 100000)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                checked_join(general, pd.concat([infrastructure, infrastructure.iloc[[0]]]), directory)
        # 100,000 m / (20 km2 * 1,000,000) = .005 m/m2 = 5 km/km2.
        raw = 100000 / (20 * 1_000_000)
        values = numeric_inputs(100000, 20, raw * 1000)
        np.testing.assert_allclose(values, [100000, 5000, 5])
        for bad in [None, "N/A", "..", "-", float("nan"), float("inf"), 0, -1]:
            with self.assertRaises(ValueError):
                numeric_inputs(bad, 20, 5)
        with self.assertRaises(ValueError):
            numeric_inputs(100000, 20, -1)
        self.assertEqual(numeric_inputs(100000, 20, 0)[2], 0)
        self.assertTrue(plausibility_flags(np.array([100000, 5000, 101]), 20))

    def test_transitive_groups_quarantine_whole_component(self):
        manifest = pd.DataFrame(dict(city_id=list("abcdefghij"), split_group=["ab", "ab"] + list("cdefghij")))
        matched = pd.DataFrame(dict(city_id=["b", "c"], ghsl_urban_centre_id=["1", "1"]))
        group = union_groups(manifest, matched)
        self.assertEqual(group["a"], group["c"])
        original = pd.DataFrame(dict(city_id=list("abcdefghij"), partition=["development", "development", "test"] + ["development"] * 7, fold=0))
        # b is missing numeric inputs but MUST still bridge a and c.
        cohort = manifest[manifest.city_id != "b"]
        with tempfile.TemporaryDirectory() as directory:
            assignment, protocol = make_protocol(manifest, cohort, matched, original, 3, directory)
            self.assertFalse(protocol["followup_allowed"])
            self.assertEqual(set(assignment.loc[assignment.partition == "quarantine", "city_id"]), {"a", "c"})
            self.assertTrue((assignment.loc[assignment.partition == "development", "original_partition"] == "development").all())

    def test_feature_allowlist_alignment_and_training_only_scaling(self):
        cohort, assignments, image = fixture()
        cohort["Rank"], cohort["Traffic Commute Time Index"] = 999, 999
        matrix = feature_matrix(cohort, image.iloc[::-1])
        self.assertEqual(list(matrix.columns), FEATURE_ORDER)
        np.testing.assert_array_equal(matrix.iloc[0, :512], image.iloc[0])
        bad = matrix.assign(traffic_index=cohort.traffic_index.to_numpy())
        with self.assertRaisesRegex(ValueError, "allowlist"):
            aligned_data(cohort, assignments, bad)
        train = matrix.iloc[:12]
        model = make_estimator("combined", 10).fit(train, cohort.traffic_index.iloc[:12])
        numeric = model.named_steps["features"].named_transformers_["numeric"].named_steps["standardscaler"]
        np.testing.assert_allclose(numeric.mean_, np.log1p(train[NUMERIC_FEATURES]).mean())
        image_scaler = model.named_steps["features"].named_transformers_["image"]
        np.testing.assert_allclose(image_scaler.mean_, train[IMAGE_FEATURES].mean())
        before = numeric.mean_.copy()
        model.predict(matrix.iloc[12:] * 100)
        np.testing.assert_array_equal(before, numeric.mean_)

    def test_cache_provenance_and_subset_order(self):
        manifest = pd.DataFrame(dict(city_id=["a", "b", "c"], image_sha256=["aa", "bb", "cc"]))
        features = np.arange(3 * 512, dtype=np.float32).reshape(3, 512)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            manifest.to_csv(out / "manifest.csv", index=False)
            np.savez_compressed(out / "features.npz", features=features, city_ids=manifest.city_id.to_numpy(dtype=str))
            (out / "cnn_state.pt").write_bytes(b"fixture state")
            write_json(out / "cnn_config.json", cnn_config())
            metadata = dict(config=dict(manifest=manifest_fingerprint(manifest), cnn=cnn_config(), versions={"torch": "fixture"},
                implementation={name: file_hash(Path(__file__).parents[1] / "src/atlus" / name) for name in ["features.py", "preprocessing.py"]}),
                cache_sha256=file_hash(out / "features.npz"), state_sha256=file_hash(out / "cnn_state.pt"))
            write_json(out / "features_metadata.json", metadata)
            with patch("atlus.context_experiment.packages", return_value={"torch": "fixture"}):
                selected = load_validated_image_cache(manifest.iloc[[2, 0]], out, 224)
                np.testing.assert_array_equal(selected, features[[2, 0]])
                bad = manifest.copy(); bad.loc[0, "image_sha256"] = "changed"
                with self.assertRaisesRegex(ValueError, "image content"):
                    load_validated_image_cache(bad, out, 224)
                with self.assertRaisesRegex(ValueError, "preprocessing"):
                    load_validated_image_cache(manifest, out, 256)
                (out / "cnn_state.pt").write_bytes(b"changed state")
                with self.assertRaisesRegex(ValueError, "Stale cache content"):
                    load_validated_image_cache(manifest, out, 224)

    def test_same_cohort_folds_reload_staleness_and_no_test_fit(self):
        cohort, assignments, image = fixture()
        matrix = feature_matrix(cohort, image)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            metrics = fit_context_models(cohort, assignments, matrix, out, alphas=(1., 100000.))
            predictions = pd.read_csv(out / "oof_predictions.csv")
            expected = set(cohort.city_id[:18])
            for _, part in predictions.groupby("model"):
                self.assertEqual(set(part.city_id), expected)
                self.assertFalse(part.city_id.duplicated().any())
            self.assertEqual(predictions.groupby("city_id").fold.nunique().max(), 1)
            self.assertAlmostEqual(metrics["baseline_constants"]["mean"], cohort.traffic_index[:18].mean())
            np.testing.assert_allclose(predictions.residual, predictions.actual_traffic_index - predictions.predicted_traffic_index)
            loaded = joblib.load(out / "combined.joblib")
            np.testing.assert_allclose(loaded.predict(matrix), make_estimator("combined", metrics["selected_alphas"]["combined"]).fit(matrix.iloc[:18], cohort.traffic_index[:18]).predict(matrix))
            self.assertEqual(metrics, fit_context_models(cohort, assignments, matrix, out, alphas=(1., 100000.)))
            self.assertEqual(followup_test(cohort, assignments, matrix, out)["status"].split(";")[0], "disabled")
            write_json(out / "protocol.json", {"followup_allowed": False})
            with self.assertRaisesRegex(ValueError, "geographic conflicts"):
                followup_test(cohort, assignments, matrix, out, enabled=True)
            write_json(out / "protocol.json", {"followup_allowed": True})
            benchmark = followup_test(cohort, assignments, matrix, out, enabled=True)
            self.assertEqual(benchmark["cities"], 6)
            self.assertEqual(benchmark, followup_test(cohort, assignments, matrix, out, enabled=True))
            followup = pd.read_csv(out / "followup_predictions.csv")
            self.assertEqual(set(followup.city_id), set(cohort.city_id[18:]))
            changed = cohort.copy(); changed.loc[18:, "traffic_index"] += 10000
            other = out / "other"; other.mkdir()
            other_metrics = fit_context_models(changed, assignments, matrix, other, alphas=(1., 100000.))
            self.assertEqual(metrics["selected_alphas"], other_metrics["selected_alphas"])
            np.testing.assert_allclose(loaded.predict(matrix), joblib.load(other / "combined.joblib").predict(matrix))
            with self.assertRaisesRegex(ValueError, "Stale"):
                fit_context_models(changed, assignments, matrix, out, alphas=(1., 100000.))
            with (out / "combined.joblib").open("ab") as stream:
                stream.write(b"modified")
            with self.assertRaisesRegex(ValueError, "modified"):
                verify_seal(out, "model_seal.json")

    def test_combined_api_reload_with_known_embedding(self):
        """Exercise inference assembly/serialization; encoder is an explicit stub."""
        from atlus.inference import predict_traffic_index_with_context
        cohort, assignments, images = fixture()
        matrix = feature_matrix(cohort, images)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            fit_context_models(cohort, assignments, matrix, out, alphas=(10.,))
            write_json(out / "cnn_config.json", cnn_config())
            (out / "cnn_state.pt").write_bytes(b"stub encoder, not pretrained weights")
            metadata = dict(packages={"torch": "stub"}, implementation={name: file_hash(Path(__file__).parents[1] / "src/atlus" / name) for name in ["features.py", "preprocessing.py"]})
            write_json(out / "inference_encoder.json", metadata)
            seal_files(out, ["cnn_config.json", "cnn_state.pt", "inference_encoder.json"], "encoder_seal.json")
            class Tensor:
                def unsqueeze(self, _): return self
                def to(self, _): return self
                def cpu(self): return self
                def numpy(self): return images.iloc[[0]].to_numpy()
            torch_stub = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
            with patch.dict("sys.modules", {"torch": torch_stub}), patch("atlus.features.load_encoder", return_value=(lambda _: Tensor(), "cpu")), patch("atlus.preprocessing.image_tensor", return_value=Tensor()), patch("atlus.context_experiment.packages", return_value=metadata["packages"]):
                score = predict_traffic_index_with_context("unused.png", 100000, 50, 5, out)
            self.assertAlmostEqual(score, float(joblib.load(out / "combined.joblib").predict(matrix.iloc[[0]])[0]))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"), "torch/torchvision unavailable")
    def test_actual_encoder_combined_reload(self):
        import torch
        from torchvision.models import resnet18
        from atlus.inference import predict_traffic_index_with_context
        from atlus.preprocessing import image_tensor
        from test_pipeline import road_image
        cohort, assignments, images = fixture()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory); path = out / "road.png"; road_image(path)
            encoder = resnet18(weights=None); encoder.fc = torch.nn.Identity()
            encoder.eval().requires_grad_(False)
            torch.save(encoder.state_dict(), out / "cnn_state.pt")
            write_json(out / "cnn_config.json", cnn_config())
            write_json(out / "inference_encoder.json", dict(packages=packages(("torch", "torchvision", "Pillow", "numpy")), implementation={name: file_hash(Path(__file__).parents[1] / "src/atlus" / name) for name in ["features.py", "preprocessing.py"]}))
            seal_files(out, ["cnn_config.json", "cnn_state.pt", "inference_encoder.json"], "encoder_seal.json")
            with torch.inference_mode():
                images.iloc[0] = encoder(image_tensor(path, cnn_config()["preprocessing"]).unsqueeze(0)).numpy()[0]
            matrix = feature_matrix(cohort, images)
            fit_context_models(cohort, assignments, matrix, out, alphas=(10.,))
            with patch("torch.cuda.is_available", return_value=False):
                score = predict_traffic_index_with_context(path, 100000, 50, 5, out)
            self.assertAlmostEqual(score, float(joblib.load(out / "combined.joblib").predict(matrix.iloc[[0]])[0]), places=5)


if __name__ == "__main__":
    unittest.main()
