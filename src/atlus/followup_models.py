"""Small preset models, training-only transforms, and portable follow-up inference."""

import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from .commute_models import TARGETS
from .data import write_json
from .feature_experiment import RIDGE_GRID, TREE_GRID, estimator, packages
from .feature_models import FeaturePreprocessor, predict_mlp
from .graph_experiment import seal, verify_seal
from .graph_statistics import FEATURE_NAMES, extract_graph_features, feature_matrix
from .road_attributes import (CITY_COVERAGE, COHORT_COVERAGE, EXTRA_COLUMNS, FAMILIES,
                              LOG_EXTRA, extract_attributes, schema as attribute_schema)

NEURAL_CONFIGS = {
    "reference": dict(hidden=[32, 16], dropout=.1, weight_decay=.001, loss="l1"),
    "small16": dict(hidden=[16], dropout=0., weight_decay=.001, loss="l1"),
    "small32": dict(hidden=[32], dropout=.1, weight_decay=.001, loss="l1"),
    "regular16": dict(hidden=[16], dropout=.1, weight_decay=.01, loss="l1"),
    "regular32": dict(hidden=[32], dropout=.1, weight_decay=.01, loss="l1"),
    "smooth": dict(hidden=[32, 16], dropout=.1, weight_decay=.001, loss="smooth_l1"),
}
ENSEMBLE_SEEDS = (42, 43, 44)
BOOST_GRID = {"model__learning_rate": [.03, .1], "model__max_depth": [2, 3], "model__min_samples_leaf": [5, 10]}


class RoadPreprocessor(FeaturePreprocessor):
    """Extend the original fixed transforms, while reusing its median/flag/scaler logic."""
    def __init__(self, columns=FEATURE_NAMES):
        self.columns = columns

    def _raw(self, frame):
        columns = tuple(self.columns)
        if (not hasattr(frame, "columns") or tuple(frame.columns) != columns
                or columns[:len(FEATURE_NAMES)] != FEATURE_NAMES
                or len(set(columns)) != len(columns) or set(columns) - set(FEATURE_NAMES) - set(EXTRA_COLUMNS)):
            raise ValueError("Use the declared graph-only columns in their saved order")
        values = super()._raw(frame.loc[:, FEATURE_NAMES])
        extras = frame.iloc[:, len(FEATURE_NAMES):].to_numpy(dtype=float, copy=True)
        if np.isinf(extras).any() or (extras < 0).any():
            raise ValueError("Invalid nonnegative observed-attribute summaries")
        for i, name in enumerate(columns[len(FEATURE_NAMES):]):
            if name in LOG_EXTRA:
                extras[:, i] = np.log1p(extras[:, i])
            if hasattr(self, "disabled_attributes_") and name in self.disabled_attributes_:
                extras[:, i] = np.nan
        return np.column_stack([values, extras])

    def fit(self, frame, y=None):
        self.disabled_attributes_ = set()
        for names in FAMILIES.values():
            if names[0] in frame and frame[names[0]].ge(CITY_COVERAGE).mean() < COHORT_COVERAGE:
                self.disabled_attributes_.update(names)
        super().fit(frame, y)
        self.n_features_in_ = len(self.columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array([*self.columns, *(f"missing__{n}" for n in self.columns)])


def conventional(name, columns, seed):
    if name == "boost_absolute":
        model = Pipeline([("features", RoadPreprocessor(columns)),
            ("model", GradientBoostingRegressor(loss="absolute_error", n_estimators=200,
                                               n_iter_no_change=None, random_state=seed))])
        return model, BOOST_GRID
    model = estimator("ridge" if name == "ridge" else "extra_trees", seed)
    model.set_params(features=RoadPreprocessor(columns))
    if name == "et_absolute":
        model.set_params(model__criterion="absolute_error")
    return model, RIDGE_GRID if name == "ridge" else TREE_GRID


def build_network(width, config):
    import torch
    layers = []
    for i, size in enumerate(config["hidden"]):
        layers.extend([torch.nn.Linear(width, size), torch.nn.ReLU()])
        if i == 0:  # Matches the original 32/16 model: dropout after the first layer only.
            layers.append(torch.nn.Dropout(config["dropout"]))
        width = size
    return torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))


def train_network(x, y, settings, config, seed=42, device="cpu", epochs=None, validation=None):
    import pandas as pd
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    preprocessing = RoadPreprocessor(tuple(x.columns)).fit(x)
    values = preprocessing.transform(x).astype(np.float32)
    target = np.asarray(y, float)
    mean, scale = float(target.mean()), float(target.std()) or 1.
    model = build_network(values.shape[1], config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=config["weight_decay"])
    batches = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(values),
        torch.tensor((target - mean) / scale, dtype=torch.float32)), batch_size=settings["batch_size"],
        shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    fitted = dict(model=model, preprocessing=preprocessing, target_mean=mean, target_scale=scale,
                  architecture=config, seed=seed)
    history, best, chosen, stale = [], float("inf"), 1, 0
    for epoch in range(1, (epochs or settings["max_epochs"]) + 1):
        model.train()
        total = 0.
        for bx, by in batches:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(bx).flatten()
            loss = (torch.nn.functional.l1_loss(output, by) if config["loss"] == "l1" else
                    torch.nn.functional.smooth_l1_loss(output, by, beta=1.))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite neural loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach()) * len(by)
        record = dict(epoch=epoch, train_objective=total / len(target))
        if validation is not None:
            vx, vy = validation
            score = float(np.abs(predict_mlp(fitted, vx, device) - np.asarray(vy)).mean())
            record["inner_validation_mae"] = score
            if score < best - 1e-4:
                best, chosen, stale = score, epoch, 0
            else:
                stale += 1
        history.append(record)
        if validation is not None and stale >= settings["patience"]:
            break
    return fitted, pd.DataFrame(history), chosen if validation is not None else (epochs or settings["max_epochs"])


def predict_fitted(fitted, x, device="cpu"):
    if isinstance(fitted, list):
        return np.mean([predict_fitted(member, x, device) for member in fitted], axis=0)
    if isinstance(fitted, dict):
        return predict_mlp(fitted, x, device)
    return fitted.predict(x)


def save_model(directory, fitted, target, columns, extraction, selection, implementation):
    import importlib.metadata
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    members = fitted if isinstance(fitted, list) else [fitted]
    descriptions = []
    for i, member in enumerate(members):
        if isinstance(member, dict):
            import torch
            torch.save({k: v.detach().cpu() for k, v in member["model"].state_dict().items()}, directory / f"weights_{i}.pt")
            joblib.dump(member["preprocessing"], directory / f"preprocessing_{i}.joblib")
            descriptions.append(dict(kind="neural", architecture=member["architecture"],
                target_mean=member["target_mean"], target_scale=member["target_scale"], seed=member["seed"], torch=str(torch.__version__)))
        else:
            joblib.dump(member, directory / f"estimator_{i}.joblib")
            descriptions.append(dict(kind="conventional"))
    write_json(directory / "model.json", dict(target=target, definition=TARGETS[target], columns=list(columns),
        extraction=extraction, selection=selection, members=descriptions, implementation=implementation,
        packages=packages(), sklearn=importlib.metadata.version("scikit-learn"), attribute_schema=attribute_schema()))


def load_model(directory, implementation):
    if not verify_seal(directory):
        raise ValueError("Model directory is not completed/sealed")
    directory = Path(directory)
    info = json.loads((directory / "model.json").read_text())
    if (info["implementation"] != implementation or info["packages"] != packages()
            or info["definition"] != TARGETS[info["target"]] or info["attribute_schema"] != attribute_schema()):
        raise ValueError("Restore recorded source/packages/target schema for inference")
    members = []
    for i, description in enumerate(info["members"]):
        if description["kind"] == "neural":
            import torch
            if str(torch.__version__) != description["torch"]:
                raise ValueError("Restore the model's recorded PyTorch version")
            model = build_network(2 * len(info["columns"]), description["architecture"])
            model.load_state_dict(torch.load(directory / f"weights_{i}.pt", map_location="cpu", weights_only=True))
            members.append(dict(model=model, preprocessing=joblib.load(directory / f"preprocessing_{i}.joblib"),
                target_mean=description["target_mean"], target_scale=description["target_scale"]))
        else:
            members.append(joblib.load(directory / f"estimator_{i}.joblib"))
    return members, info


def predict_graph(graphml, model_dir):
    import pandas as pd
    from .followup_experiment import implementation_hash
    fitted, info = load_model(model_dir, implementation_hash())
    features, _ = extract_graph_features(graphml, **info["extraction"])
    frame = feature_matrix(pd.DataFrame([dict(city_id="inference", **features)]))
    if len(info["columns"]) > len(FEATURE_NAMES):
        extra = extract_attributes(graphml)["features"]
        for name in info["columns"][len(FEATURE_NAMES):]:
            frame[name] = extra[name]
    prediction = float(predict_fitted(fitted, frame.loc[:, info["columns"]])[0])
    if not np.isfinite(prediction):
        raise ValueError("Nonfinite inference")
    return dict(target=info["target"], **info["definition"], prediction=prediction)
