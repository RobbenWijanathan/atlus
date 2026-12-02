"""Frozen ResNet18 extraction with content-validated, ordered feature caches."""

import importlib.metadata
import json
from pathlib import Path

import numpy as np

from .data import file_hash, manifest_fingerprint, write_json
from .preprocessing import image_tensor, preprocessing_config

WEIGHTS_ID = "ResNet18_Weights.IMAGENET1K_V1"


def cnn_config(image_size=224):
    return dict(architecture="resnet18", weights=WEIGHTS_ID, feature_dim=512,
                preprocessing=preprocessing_config(image_size))


def load_encoder(state_path=None, device=None):
    import torch
    from torchvision.models import ResNet18_Weights, resnet18
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if state_path is None else None)
    model.fc = torch.nn.Identity()
    if state_path is not None:
        model.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    return model.to(device).eval(), device


def verify_feature_alignment(manifest, city_ids, features):
    if list(city_ids) != manifest.city_id.tolist():
        raise ValueError("Feature city IDs/order do not match the manifest")
    if features.shape != (len(manifest), 512) or not np.isfinite(features).all():
        raise ValueError("Invalid feature shape or non-finite CNN features")


def verify_cached_features(manifest, features, cache_path):
    """Reject a reordered/replaced in-memory matrix, not just mismatched IDs."""
    with np.load(cache_path, allow_pickle=False) as cache:
        verify_feature_alignment(manifest, cache["city_ids"], cache["features"])
        if not np.array_equal(features, cache["features"]):
            raise ValueError("In-memory features differ from the city-aligned feature cache")


def extract_features(manifest, dataset_root, output_dir, image_size=224, batch_size=16):
    import torch
    from torch.utils.data import DataLoader, Dataset
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    out, root = Path(output_dir), Path(dataset_root)
    out.mkdir(parents=True, exist_ok=True)
    for row in manifest.itertuples():
        if file_hash(root / row.image_path) != row.image_sha256:
            raise ValueError(f"Image changed after audit: {row.city_id}; rebuild in a new run")
    config = cnn_config(image_size)
    # Version/source checks also reject changes to extraction/preprocessing code.
    expected = dict(manifest=manifest_fingerprint(manifest), cnn=config,
                    versions={name: importlib.metadata.version(name) for name in ["torch", "torchvision", "Pillow", "numpy"]},
                    implementation={name: file_hash(Path(__file__).with_name(name)) for name in ["features.py", "preprocessing.py"]},
                    device="cuda" if torch.cuda.is_available() else "cpu", batch_size=batch_size)
    cache, metadata, state = out / "features.npz", out / "features_metadata.json", out / "cnn_state.pt"
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        config_path = out / "cnn_config.json"
        if saved["config"] != expected or not cache.exists() or not state.exists() or not config_path.exists():
            raise ValueError("Stale or incomplete feature cache; use a new run directory")
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Saved CNN configuration differs from feature cache")
        if saved["cache_sha256"] != file_hash(cache) or saved["state_sha256"] != file_hash(state):
            raise ValueError("Feature cache/model content changed")
        with np.load(cache, allow_pickle=False) as stored:
            features, ids = stored["features"], stored["city_ids"]
        verify_feature_alignment(manifest, ids, features)
        return features
    model, device = load_encoder(device=expected["device"])

    class RoadImages(Dataset):
        def __len__(self):
            return len(manifest)

        def __getitem__(self, index):
            return image_tensor(root / manifest.iloc[index].image_path, config["preprocessing"])

    loader = DataLoader(RoadImages(), batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=device == "cuda")
    batches = []
    with torch.inference_mode():
        for batch in loader:
            batches.append(model(batch.to(device)).cpu().numpy())
    features = np.concatenate(batches).astype(np.float32)
    verify_feature_alignment(manifest, manifest.city_id, features)
    np.savez_compressed(cache, city_ids=manifest.city_id.to_numpy(dtype=str), features=features)
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, state)
    write_json(out / "cnn_config.json", config)
    write_json(metadata, dict(config=expected, cache_sha256=file_hash(cache), state_sha256=file_hash(state)))
    return features
