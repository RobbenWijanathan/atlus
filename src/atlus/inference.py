"""Image-only prediction from a self-contained saved model directory."""

import json
from pathlib import Path

import joblib

from .features import cnn_config, load_encoder
from .preprocessing import image_tensor


def predict_traffic_index(image_path, model_dir):
    """Return original-unit Traffic Index. Load only trusted model artifacts."""
    import torch
    model_dir = Path(model_dir)
    required = ["cnn_config.json", "cnn_state.pt", "ridge.joblib"]
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete model directory; missing {missing}")
    config = json.loads((model_dir / "cnn_config.json").read_text())
    if config != cnn_config(config["preprocessing"]["image_size"]):
        raise ValueError("Unsupported CNN configuration; reload the source version recorded in run.json")
    model, device = load_encoder(model_dir / "cnn_state.pt")
    tensor = image_tensor(image_path, config["preprocessing"]).unsqueeze(0).to(device)
    with torch.inference_mode():
        features = model(tensor).cpu().numpy()
    prediction = joblib.load(model_dir / "ridge.joblib").predict(features)[0]
    return float(prediction)


def predict_traffic_index_with_context(image_path, population, urban_area_km2,
                                     road_density_km_per_km2, model_dir):
    """Combined model: image AND compatible urban-centre statistics required."""
    from .context_experiment import predict_traffic_index_with_context as predict
    return predict(image_path, population, urban_area_km2, road_density_km_per_km2, model_dir)
