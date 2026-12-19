"""Feature subsets and target-aware inference for experiment 04."""

from pathlib import Path

import numpy as np

from .data import fingerprint
from .feature_models import (FeaturePreprocessor, load_feature_model, predict_mlp,
                             save_feature_model)
from .graph_experiment import verify_seal
from .graph_statistics import FEATURE_NAMES, extract_graph_features, feature_matrix

TARGETS = {
    "time_index": dict(column="Time Index(in minutes)", name="Average one-way commute time", units="minutes"),
    "traffic_index": dict(column="Traffic Index", name="Traffic Index", units="index units"),
}
FEATURE_SETS = {
    "size": ("node_count", "physical_segment_count", "physical_length_km", "covered_node_hull_area_km2"),
    "full": FEATURE_NAMES,
}
COMPARISONS = (("baseline", "median"), ("size", "ridge"), ("full", "ridge"),
               ("size", "extra_trees"), ("full", "extra_trees"), ("full", "mlp"))


class SubsetPreprocessor(FeaturePreprocessor):
    """Reuse existing transforms/imputation/scaling, with an explicit smaller allowlist."""
    def __init__(self, feature_set="size"):
        self.feature_set = feature_set

    def _raw(self, frame):
        columns = FEATURE_SETS[self.feature_set]
        if not hasattr(frame, "columns") or list(frame.columns) != list(columns):
            raise ValueError("Use the declared graph feature subset in its saved order")
        # The parent validates/log-transforms the original schema. Only selected
        # columns reach its training statistics and the estimator (8 or 94 inputs).
        values = super()._raw(frame.reindex(columns=FEATURE_NAMES))
        return values[:, [FEATURE_NAMES.index(name) for name in columns]]

    def fit(self, frame, y=None):
        super().fit(frame, y)
        self.n_features_in_ = len(FEATURE_SETS[self.feature_set])
        return self

    def get_feature_names_out(self, input_features=None):
        columns = FEATURE_SETS[self.feature_set]
        return np.array([*columns, *(f"missing__{name}" for name in columns)])


def subset(x, feature_set):
    return x.loc[:, FEATURE_SETS["full" if feature_set == "baseline" else feature_set]]


def model_code_hash():
    return fingerprint(Path(__file__).read_text(encoding="utf-8"))


def save_commute_model(directory, model, fitted, extraction, target, feature_set, fit_info):
    if target not in TARGETS or (feature_set, model) not in COMPARISONS:
        raise ValueError("Unknown target/model/feature-set combination")
    save_feature_model(directory, model, fitted, extraction, dict(**fit_info,
        target=target, target_definition=TARGETS[target], feature_set=feature_set,
        commute_model_code=model_code_hash()))


def predict_commute_from_graph(graphml_path, model_dir, model_name="extra_trees"):
    """Predict from one comparable city graph, without labels or demographic tables."""
    import pandas as pd

    if not verify_seal(model_dir):
        raise ValueError("Model directory lacks a completed integrity seal")
    fitted, info = load_feature_model(model_dir, model_name)
    if model_name == "mlp":
        import torch
        if str(torch.__version__) != info["torch_version"]:
            raise ValueError("Restore the saved model's recorded PyTorch version")
    saved = info["fit_info"]
    target, feature_set = saved["target"], saved["feature_set"]
    if (target not in TARGETS or saved["target_definition"] != TARGETS[target]
            or saved["commute_model_code"] != model_code_hash()
            or (feature_set, model_name) not in COMPARISONS):
        raise ValueError("Incompatible target/subset/source metadata; use the model's original source")
    features, _ = extract_graph_features(graphml_path, **info["extraction"])
    x = feature_matrix(pd.DataFrame([dict(city_id="inference_graph", **features)]))
    values = subset(x, feature_set)
    prediction = predict_mlp(fitted, values)[0] if model_name == "mlp" else fitted.predict(values)[0]
    if not np.isfinite(prediction):
        raise ValueError("Nonfinite prediction")
    return dict(target=target, name=TARGETS[target]["name"], units=TARGETS[target]["units"],
                prediction=float(prediction), model=model_name, feature_set=feature_set)
