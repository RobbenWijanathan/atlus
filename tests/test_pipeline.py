"""Small correctness checks; no dataset download or full training required."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from atlus.data import choose_label, city_identity, normalize_name, write_json
from atlus.features import cnn_config, verify_feature_alignment
from atlus.preprocessing import prepare_image, preprocessing_config
from atlus.splits import create_or_load_splits, validate_splits
from atlus.training import evaluate_final, fit_models


def synthetic_manifest():
    return pd.DataFrame([dict(city_id=f"city_{i:02}", city=f"City {i}", country="Example",
                              traffic_index=80.0 + i * 3, split_group=f"metro_{i // 2:02}",
                              image_path=f"{i}.png", image_sha256=str(i)) for i in range(36)])


def road_image(path, with_margin=False):
    image = Image.new("RGB", (80, 50), "black")
    draw = ImageDraw.Draw(image)
    draw.line([(0, 2), (40, 25), (79, 48)], fill="white", width=2)
    draw.line([(20, 0), (30, 49)], fill="white", width=1)
    if with_margin:
        framed = Image.new("RGB", (120, 110), "white")
        framed.paste(image, (20, 30))
        image = framed
    image.save(path)


class PipelineChecks(unittest.TestCase):
    def test_homonyms_require_override_and_hyphens_normalize(self):
        labels = ["London, Canada", "London, United Kingdom"]
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            choose_label("london", labels, {})
        self.assertEqual(choose_label("london", labels, {"london": {"csv_city": labels[1]}}), labels[1])
        self.assertNotEqual(city_identity(labels[0]), city_identity(labels[1]))
        self.assertEqual(normalize_name("Cluj-Napoca"), normalize_name("cluj_napoca"))

    def test_preprocessing_preserves_edge_roads_and_removes_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            clean, framed = Path(directory) / "clean.png", Path(directory) / "frame.png"
            road_image(clean)
            road_image(framed, True)
            np.testing.assert_array_equal(prepare_image(clean), prepare_image(framed))
            self.assertEqual(prepare_image(clean).size, (224, 224))
            Image.new("RGB", (20, 20), "black").save(clean)
            with self.assertRaisesRegex(ValueError, "Blank"):
                prepare_image(clean)

    def test_group_splits_persist_and_reject_changed_data(self):
        manifest = synthetic_manifest()
        with tempfile.TemporaryDirectory() as directory:
            splits = create_or_load_splits(manifest, directory)
            pd.testing.assert_frame_equal(splits, create_or_load_splits(manifest, directory))
            bad = splits.copy()
            bad.loc[0, "partition"] = "test" if bad.loc[1, "partition"] == "development" else "development"
            with self.assertRaisesRegex(ValueError, "Metropolitan"):
                validate_splits(manifest, bad, 5)
            changed = manifest.copy()
            changed.loc[0, "traffic_index"] += 1
            with self.assertRaisesRegex(ValueError, "Stale"):
                create_or_load_splits(changed, directory)

    def test_feature_alignment_rejects_reordered_cities(self):
        manifest = synthetic_manifest()
        features = np.zeros((len(manifest), 512))
        verify_feature_alignment(manifest, manifest.city_id, features)
        with self.assertRaisesRegex(ValueError, "order"):
            verify_feature_alignment(manifest, manifest.city_id.iloc[::-1], features)

    def test_selection_does_not_fit_test_targets_and_reload_matches(self):
        manifest = synthetic_manifest()
        features = np.random.default_rng(3).normal(size=(len(manifest), 512)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            splits = create_or_load_splits(manifest, out)
            np.savez_compressed(out / "features.npz", features=features, city_ids=manifest.city_id.to_numpy(dtype=str))
            with self.assertRaisesRegex(ValueError, "In-memory features"):
                fit_models(manifest, splits, features[::-1], out, alphas=(1.0, 10.0))
            fit_models(manifest, splits, features, out, alphas=(1.0, 10.0))
            fitted = joblib.load(out / "mean.joblib")
            dev = splits.partition.to_numpy() == "development"
            self.assertAlmostEqual(float(fitted.constant_.item()), manifest.loc[dev, "traffic_index"].mean())
            ridge = joblib.load(out / "ridge.joblib")
            before = ridge.predict(features)
            fit_models(manifest, splits.iloc[::-1], features, out, alphas=(1.0, 10.0))
            np.testing.assert_allclose(before, joblib.load(out / "ridge.joblib").predict(features))
            # Changed test labels cannot affect development fits or chosen alpha.
            changed = manifest.copy()
            changed.loc[~dev, "traffic_index"] += 10000
            other = out / "other"
            other.mkdir()
            np.savez_compressed(other / "features.npz", features=features, city_ids=manifest.city_id.to_numpy(dtype=str))
            a = fit_models(changed, splits, features, other, alphas=(1.0, 10.0))
            self.assertEqual(a["best_alpha"], json.loads((out / "selection.json").read_text())["best_alpha"])
            np.testing.assert_allclose(before, joblib.load(other / "ridge.joblib").predict(features))
            result = evaluate_final(manifest, splits, features, out)
            self.assertEqual(result, evaluate_final(manifest, splits, features, out))
            predictions = pd.read_csv(out / "test_predictions_ridge.csv")
            np.testing.assert_allclose(predictions.residual, predictions.actual_traffic_index - predictions.predicted_traffic_index)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"), "torch/torchvision unavailable")
    def test_image_only_saved_cnn_reload_matches_training_transform(self):
        import torch
        from torchvision.models import resnet18
        from atlus.inference import predict_traffic_index
        from atlus.preprocessing import image_tensor
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path = out / "new.png"
            road_image(path, True)
            # Random encoder tests serialization only; not a pretrained-quality test.
            torch.manual_seed(4)
            encoder = resnet18(weights=None)
            encoder.fc = torch.nn.Identity()
            encoder.eval().requires_grad_(False)
            torch.save(encoder.state_dict(), out / "cnn_state.pt")
            config = cnn_config()
            write_json(out / "cnn_config.json", config)
            with torch.inference_mode():
                feature = encoder(image_tensor(path, config["preprocessing"]).unsqueeze(0)).numpy()
            x = np.random.default_rng(5).normal(size=(8, 512))
            model = make_pipeline(StandardScaler(), Ridge()).fit(x, np.arange(8) + 100)
            joblib.dump(model, out / "ridge.joblib")
            with patch("torch.cuda.is_available", return_value=False):
                actual = predict_traffic_index(path, out)
            self.assertAlmostEqual(actual, float(model.predict(feature)[0]), places=5)


if __name__ == "__main__":
    unittest.main()
