"""Training-only feature preprocessing, a small MLP, and offline inference."""

import json
import importlib.metadata
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .data import file_hash, fingerprint, write_json
from .graph_statistics import (FEATURE_NAMES, LOG_FEATURES, extract_graph_features, extraction_code_hash,
                               extraction_versions, feature_matrix, feature_schema)


class FeaturePreprocessor(TransformerMixin, BaseEstimator):
    """Fixed log transforms, training medians, 47 fixed missing flags, training scaling."""
    def _raw(self, frame):
        if not isinstance(frame, pd.DataFrame) or list(frame.columns) != list(FEATURE_NAMES):
            raise ValueError("Use the exact allowlisted graph feature columns in saved order")
        values = frame.to_numpy(dtype=float, copy=True)
        if np.isinf(values).any():
            raise ValueError("Infinite feature values are invalid")
        indices = [FEATURE_NAMES.index(name) for name in LOG_FEATURES]
        if (values[:, indices] < 0).any():
            raise ValueError("Negative count/distance features cannot receive log1p")
        values[:, indices] = np.log1p(values[:, indices])
        return values

    def _filled(self, values):
        filled, missing = np.where(np.isnan(values), self.medians_, values), np.isnan(values).astype(float)
        # An unseen value in a wholly missing training column must not activate untrained MLP weights.
        filled[:, self.all_missing_] = 0
        missing[:, self.all_missing_] = 0
        return np.column_stack([filled, missing])

    def fit(self, frame, y=None):
        values = self._raw(frame)
        self.all_missing_ = np.isnan(values).all(axis=0)
        # A wholly missing training feature gets zero plus its missing flag, not an invented measurement.
        self.medians_ = np.array([np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0
                                  for column in values.T])
        self.scaler_ = StandardScaler().fit(self._filled(values))
        self.training_city_ids_ = frame.index.astype(str).tolist()
        self.n_features_in_ = len(FEATURE_NAMES)
        return self

    def transform(self, frame):
        check_is_fitted(self, "scaler_")
        return self.scaler_.transform(self._filled(self._raw(frame)))

    def get_feature_names_out(self, input_features=None):
        return np.array([*FEATURE_NAMES, *(f"missing__{name}" for name in FEATURE_NAMES)])


def build_mlp(input_size):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(input_size, 32), torch.nn.ReLU(), torch.nn.Dropout(.1),
                               torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))


def train_mlp(x, y, settings, device="cpu", epochs=300, validation=None):
    """Inner selection and outer refits both start from scratch with training-only preprocessing."""
    import torch
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings["seed"])
    preprocessing = FeaturePreprocessor().fit(x)
    values = preprocessing.transform(x).astype(np.float32)
    y = np.asarray(y, dtype=float)
    target_mean, target_scale = float(y.mean()), float(y.std()) or 1.0
    model = build_mlp(values.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.001)
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(values),
        torch.tensor((y - target_mean) / target_scale, dtype=torch.float32))
    batches = torch.utils.data.DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(settings["seed"]), num_workers=0)
    bundle = dict(model=model, preprocessing=preprocessing, target_mean=target_mean, target_scale=target_scale)
    history, best_score, best_epoch, stale = [], float("inf"), 1, 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch_x, batch_y in batches:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.l1_loss(model(batch_x).flatten(), batch_y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite MLP loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch_y)
        record = dict(epoch=epoch, train_mae=loss_sum / len(y) * target_scale)
        if validation is not None:
            valid_x, valid_y = validation
            score = float(np.abs(predict_mlp(bundle, valid_x, device) - np.asarray(valid_y)).mean())
            record["inner_validation_mae"] = score
            if score < best_score - 1e-4:
                best_score, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
        history.append(record)
        if validation is not None and stale >= settings["patience"]:
            break
    return bundle, pd.DataFrame(history), best_epoch if validation is not None else epochs


def predict_mlp(bundle, x, device="cpu"):
    import torch
    bundle["model"].eval()
    values = torch.tensor(bundle["preprocessing"].transform(x), dtype=torch.float32, device=device)
    with torch.inference_mode():
        prediction = bundle["model"](values).flatten().cpu().numpy().astype(float)
    return prediction * bundle["target_scale"] + bundle["target_mean"]


def model_code_hash():
    return fingerprint(Path(__file__).read_text(encoding="utf-8"))


def save_feature_model(directory, name, fitted, extraction, fit_info):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    info = dict(name=name, extraction=extraction, feature_schema=feature_schema(), extraction_code=extraction_code_hash(),
                model_code=model_code_hash(), extraction_packages=extraction_versions(), fit_info=fit_info,
                sklearn_version=importlib.metadata.version("scikit-learn"))
    if name == "mlp":
        import torch
        weights, prep = directory / "mlp_weights.pt", directory / "mlp_preprocessing.joblib"
        temporary = weights.with_suffix(".tmp")
        torch.save({key: value.detach().cpu() for key, value in fitted["model"].state_dict().items()}, temporary)
        temporary.replace(weights)
        joblib.dump(fitted["preprocessing"], prep)
        info.update(target_mean=fitted["target_mean"], target_scale=fitted["target_scale"],
                    input_size=2 * len(FEATURE_NAMES), torch_version=str(torch.__version__))
        files = [weights, prep]
    else:
        path = directory / f"{name}.joblib"
        joblib.dump(fitted, path)
        files = [path]
    info["files"] = {p.name: file_hash(p) for p in files}
    write_json(directory / f"{name}.json", info)


def load_feature_model(directory, name="mlp"):
    if name not in {"mean", "median", "ridge", "extra_trees", "mlp"}:
        raise ValueError("Unknown model name")
    directory = Path(directory)
    info = json.loads((directory / f"{name}.json").read_text())
    if (info["feature_schema"] != feature_schema() or info["extraction_code"] != extraction_code_hash()
            or info["model_code"] != model_code_hash()):
        raise ValueError("Stale model feature schema/source; use its original Git revision")
    if info["extraction_packages"] != extraction_versions():
        raise ValueError("Feature extraction package versions changed; install the model's saved versions")
    if info["sklearn_version"] != importlib.metadata.version("scikit-learn"):
        raise ValueError("Saved preprocessing requires its recorded scikit-learn version")
    for filename, digest in info["files"].items():
        if file_hash(directory / filename) != digest:
            raise ValueError(f"Modified/incomplete model artifact: {filename}")
    if name != "mlp":
        return joblib.load(directory / f"{name}.joblib"), info
    import torch
    model = build_mlp(info["input_size"])
    model.load_state_dict(torch.load(directory / "mlp_weights.pt", map_location="cpu", weights_only=True))
    model.eval()
    return dict(model=model, preprocessing=joblib.load(directory / "mlp_preprocessing.joblib"),
                target_mean=info["target_mean"], target_scale=info["target_scale"]), info


def predict_traffic_index_from_graph_features(graphml_path, model_dir, model_name="mlp"):
    """Offline inference from one compatible GraphML; no labels or city lookup required."""
    fitted, info = load_feature_model(model_dir, model_name)
    features, _ = extract_graph_features(graphml_path, **info["extraction"])
    x = feature_matrix(pd.DataFrame([dict(city_id="inference_graph", **features)]))
    prediction = predict_mlp(fitted, x)[0] if model_name == "mlp" else fitted.predict(x)[0]
    if not np.isfinite(prediction):
        raise ValueError("Nonfinite prediction")
    return float(prediction)
