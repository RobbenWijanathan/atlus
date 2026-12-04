"""Five relative Traffic Index levels, small classifiers, and offline inference.

Traffic Index cutpoints define labels; the ordinal head's learned thresholds
operate on a dimensionless neural score. They are different quantities.
"""

import importlib.metadata
import json
import random
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
from sklearn.exceptions import UndefinedMetricWarning

from .data import file_hash, fingerprint, write_json
from .feature_models import FeaturePreprocessor
from .graph_statistics import (FEATURE_NAMES, extract_graph_features, extraction_code_hash,
                               extraction_versions, feature_matrix, feature_schema)

CLASS_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
LABELS = np.arange(5)
NEURAL_NAMES = ("softmax_mlp", "ordinal_mlp")
CLASSIFIERS = ("majority", "median_class", "logistic", "extra_trees", *NEURAL_NAMES)
LABEL_PROTOCOL = dict(n_classes=5, method="quantile", quantile_method="linear",
    quantiles=[.2, .4, .6, .8], intervals="(-inf,c0], (c0,c1], (c1,c2], (c2,c3], (c3,+inf)",
    boundary="Equality goes to the lower class; equal targets are never split",
    duplicates="Explicit failure; no jitter, dropped classes, or automatic fallback")


def label_cutpoints(training_targets):
    values = np.asarray(training_targets, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Cutpoints require finite one-dimensional training targets")
    cuts = np.quantile(values, [.2, .4, .6, .8], method="linear")
    if not (np.diff(cuts) > 0).all():
        raise ValueError(f"Duplicate quantile cutpoints {cuts.tolist()}; five-class task cannot proceed. Review data/splits explicitly.")
    return cuts


def class_ids(values, cutpoints):
    cuts, values = np.asarray(cutpoints, float), np.asarray(values, float)
    if cuts.shape != (4,) or not np.isfinite(cuts).all() or not (np.diff(cuts) > 0).all():
        raise ValueError("Need four finite strictly increasing cutpoints")
    if not np.isfinite(values).all():
        raise ValueError("Cannot classify nonfinite targets/predictions")
    return np.searchsorted(cuts, values, side="left").astype(int)


def cumulative_targets(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.isin(labels, LABELS).all():
        raise ValueError("Expected class IDs 0..4")
    return (labels[:, None] > np.arange(4)).astype(np.float32)


def validate_probabilities(probabilities):
    p = np.asarray(probabilities, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 5 or not np.isfinite(p).all()
            or (p < -1e-7).any() or (p > 1 + 1e-7).any()
            or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Invalid five-class probabilities")
    # Only remove floating-point roundoff after checking the tolerance.
    p = np.clip(p, 0, 1)
    return p / p.sum(axis=1, keepdims=True)


def cumulative_probabilities_to_classes(q):
    q = np.asarray(q, float)
    if (q.ndim != 2 or q.shape[1] != 4 or not np.isfinite(q).all()
            or (q < 0).any() or (q > 1).any() or (np.diff(q, axis=1) > 1e-7).any()):
        raise ValueError("Cumulative probabilities must be monotonic decreasing")
    return validate_probabilities(np.column_stack([1 - q[:, 0], q[:, :-1] - q[:, 1:], q[:, -1]]))


def classification_metrics(actual, predicted):
    y, pred = np.asarray(actual), np.asarray(predicted)
    if not len(y) or y.shape != pred.shape or not np.isin(y, LABELS).all() or not np.isin(pred, LABELS).all():
        raise ValueError("Expected aligned nonempty class IDs 0..4")
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    matrix = confusion_matrix(y, pred, labels=LABELS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        kappa = float(cohen_kappa_score(y, pred, labels=LABELS, weights="quadratic"))
    error = y - pred
    return dict(macro_f1=float(f1.mean()), accuracy=float((y == pred).mean()),
        balanced_accuracy=float(recall.mean()) if (support > 0).all() else None,
        class_rank_mae=float(np.abs(error).mean()), quadratic_kappa=kappa if np.isfinite(kappa) else None,
        within_one_class_accuracy=float((np.abs(error) <= 1).mean()),
        undefined_reasons=dict(balanced_accuracy="At least one true class absent" if (support == 0).any() else None,
                              quadratic_kappa=None if np.isfinite(kappa) else "Zero expected disagreement"),
        per_class=[dict(class_id=i, class_name=CLASS_NAMES[i],
            precision=float(precision[i]) if (pred == i).any() else None,
            recall=float(recall[i]) if support[i] else None,
            f1=float(f1[i]) if support[i] or (pred == i).any() else None, support=int(support[i]),
            precision_reason="No predictions for this class" if not (pred == i).any() else None,
            recall_reason="No true cities in this class" if support[i] == 0 else None,
            f1_reason="No true or predicted cities; contributes zero to fixed-label macro-F1" if not support[i] and not (pred == i).any() else None)
            for i in range(5)], confusion_matrix=matrix.tolist())


def build_classifier(name, input_size):
    import torch
    if name not in NEURAL_NAMES:
        raise ValueError("Unknown neural architecture")

    class RankClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = torch.nn.Sequential(torch.nn.Linear(input_size, 32), torch.nn.ReLU(),
                torch.nn.Dropout(.1), torch.nn.Linear(32, 16), torch.nn.ReLU())
            self.output = torch.nn.Linear(16, 5 if name == "softmax_mlp" else 1)
            if name == "ordinal_mlp":
                self.first_threshold = torch.nn.Parameter(torch.tensor(-1.5))
                self.raw_gaps = torch.nn.Parameter(torch.full((3,), .54))

        def thresholds(self):
            gaps = torch.nn.functional.softplus(self.raw_gaps) + 1e-4
            return torch.cat([self.first_threshold.reshape(1), self.first_threshold + gaps.cumsum(0)])

        def forward(self, values):
            score = self.output(self.hidden(values))
            return score if name == "softmax_mlp" else score - self.thresholds()[None, :]

    return RankClassifier()


def neural_probabilities(bundle, x, device="cpu"):
    import torch
    model = bundle["model"].to(device)
    model.eval()
    values = torch.tensor(bundle["preprocessing"].transform(x), dtype=torch.float32, device=device)
    with torch.inference_mode():
        logits = model(values)
        p = (logits.softmax(1) if bundle["name"] == "softmax_mlp" else logits.sigmoid()).cpu().numpy()
    return validate_probabilities(p) if bundle["name"] == "softmax_mlp" else cumulative_probabilities_to_classes(p)


def train_classifier(name, x, labels, settings, device="cpu", epochs=300, validation=None):
    """Each call reinitializes weights and fits preprocessing only to x."""
    import torch
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings["seed"])
    torch.use_deterministic_algorithms(True)
    preprocessing = FeaturePreprocessor().fit(x)
    values = torch.tensor(preprocessing.transform(x), dtype=torch.float32)
    target = (torch.tensor(labels, dtype=torch.long) if name == "softmax_mlp"
              else torch.tensor(cumulative_targets(labels)))
    model = build_classifier(name, values.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.001)
    batches = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(values, target),
        batch_size=settings["batch_size"], shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(settings["seed"]))
    bundle = dict(name=name, model=model, preprocessing=preprocessing)
    history, best_key, best_epoch, stale = [], None, 1, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for bx, by in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx.to(device))
            loss = (torch.nn.functional.cross_entropy(logits, by.to(device)) if name == "softmax_mlp"
                    else torch.nn.functional.binary_cross_entropy_with_logits(logits, by.to(device)))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite neural loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(by)
        record = dict(epoch=epoch, train_loss=total / len(labels))
        if validation is not None:
            vx, vy = validation
            score = classification_metrics(vy, neural_probabilities(bundle, vx, device).argmax(1))
            record.update(stopping_macro_f1=score["macro_f1"], stopping_class_rank_mae=score["class_rank_mae"])
            key = (-score["macro_f1"], score["class_rank_mae"], epoch)
            if best_key is None or key < best_key:
                best_key, best_epoch, stale = key, epoch, 0
            else:
                stale += 1
        history.append(record)
        if validation is not None and stale >= settings["patience"]:
            break
    return bundle, pd.DataFrame(history), best_epoch if validation is not None else epochs


def estimator_probabilities(model, x):
    probabilities = np.zeros((len(x), 5))
    probabilities[:, np.asarray(model.classes_, int)] = model.predict_proba(x)
    return validate_probabilities(probabilities)


def model_code_hash():
    return fingerprint({n: Path(__file__).with_name(n).read_text(encoding="utf-8")
                        for n in ("ordinal_models.py", "feature_models.py")})


def save_classifier(directory, name, fitted, extraction, cutpoints, fit_info):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    info = dict(name=name, extraction=extraction, feature_schema=feature_schema(),
        extraction_code=extraction_code_hash(), extraction_packages=extraction_versions(), model_code=model_code_hash(),
        sklearn_version=importlib.metadata.version("scikit-learn"), class_names=CLASS_NAMES,
        traffic_index_cutpoints=np.asarray(cutpoints).tolist(), label_protocol=LABEL_PROTOCOL,
        decision_rule="argmax probability; ties choose lower class", fit_info=fit_info)
    if name in NEURAL_NAMES:
        import torch
        weights, prep = directory / f"{name}_weights.pt", directory / f"{name}_preprocessing.joblib"
        torch.save({k: v.detach().cpu() for k, v in fitted["model"].state_dict().items()}, weights)
        joblib.dump(fitted["preprocessing"], prep)
        info.update(input_size=2 * len(FEATURE_NAMES), torch_version=str(torch.__version__))
        if name == "ordinal_mlp":
            info["learned_score_thresholds"] = fitted["model"].thresholds().detach().cpu().tolist()
        files = [weights, prep]
    else:
        path = directory / f"{name}.joblib"
        joblib.dump(fitted, path)
        files = [path]
    info["files"] = {p.name: file_hash(p) for p in files}
    write_json(directory / f"{name}.json", info)


def load_classifier(directory, name="ordinal_mlp"):
    if name not in CLASSIFIERS:
        raise ValueError("Unknown classifier")
    directory = Path(directory)
    from .graph_experiment import verify_seal
    verify_seal(directory)  # Final directory seals include the model metadata itself.
    info = json.loads((directory / f"{name}.json").read_text())
    if (info["feature_schema"] != feature_schema() or info["extraction_code"] != extraction_code_hash()
            or info["model_code"] != model_code_hash() or info["label_protocol"] != LABEL_PROTOCOL
            or info["class_names"] != CLASS_NAMES or info["name"] != name):
        raise ValueError("Stale model schema/code/protocol; use the saved source revision")
    class_ids([0.], info["traffic_index_cutpoints"])
    if (info["extraction_packages"] != extraction_versions()
            or info["sklearn_version"] != importlib.metadata.version("scikit-learn")):
        raise ValueError("Model package versions differ; restore recorded versions")
    for filename, digest in info["files"].items():
        if Path(filename).name != filename or file_hash(directory / filename) != digest:
            raise ValueError("Modified/incomplete model artifact")
    if name not in NEURAL_NAMES:
        return joblib.load(directory / f"{name}.joblib"), info
    import torch
    if info["torch_version"] != str(torch.__version__):
        raise ValueError("Restore recorded torch version for reload")
    model = build_classifier(name, info["input_size"])
    model.load_state_dict(torch.load(directory / f"{name}_weights.pt", map_location="cpu", weights_only=True))
    return dict(name=name, model=model, preprocessing=joblib.load(directory / f"{name}_preprocessing.joblib")), info


def predict_traffic_level_from_graph_features(graphml_path, model_dir, model_name="ordinal_mlp"):
    """Offline city-level category inference from one graph; no label/identity lookup."""
    fitted, info = load_classifier(model_dir, model_name)
    features, _ = extract_graph_features(graphml_path, **info["extraction"])
    x = feature_matrix(pd.DataFrame([dict(city_id="inference_graph", **features)]))
    p = neural_probabilities(fitted, x) if model_name in NEURAL_NAMES else estimator_probabilities(fitted, x)
    predicted = int(p[0].argmax())
    return dict(class_id=predicted, class_name=CLASS_NAMES[predicted], probabilities=p[0].tolist(),
        class_names=CLASS_NAMES, traffic_index_cutpoints=info["traffic_index_cutpoints"],
        label_protocol=LABEL_PROTOCOL)
