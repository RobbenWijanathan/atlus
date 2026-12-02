"""Persist group-aware holdout and development-fold assignments by city ID."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .data import file_hash, manifest_fingerprint, write_json


def validate_splits(manifest, assignments, cv_folds):
    if assignments.city_id.duplicated().any() or set(assignments.city_id) != set(manifest.city_id):
        raise ValueError("Saved split city IDs do not match the manifest")
    table = manifest[["city_id", "split_group"]].merge(assignments, on="city_id", validate="one_to_one")
    if not set(table.partition) == {"development", "test"}:
        raise ValueError("Expected nonempty development and test partitions")
    if table.groupby("split_group").partition.nunique().max() > 1:
        raise ValueError("Metropolitan group crosses development/test boundary")
    dev = table[table.partition == "development"]
    if set(dev.fold) != set(range(cv_folds)) or (table.loc[table.partition == "test", "fold"] != -1).any():
        raise ValueError("Missing or invalid fold assignments")
    if dev.groupby("split_group").fold.nunique().max() > 1:
        raise ValueError("Metropolitan group crosses CV validation folds")
    if len(table[table.partition == "test"]) < 2 or dev.groupby("fold").size().min() < 2:
        raise ValueError("Each evaluation partition needs at least two cities for R²")
    return assignments.set_index("city_id").loc[manifest.city_id].reset_index()


def create_or_load_splits(manifest, output_dir, random_seed=42, test_fraction=0.2, cv_folds=5):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path, meta_path = out / "splits.csv", out / "splits_metadata.json"
    expected = dict(manifest=manifest_fingerprint(manifest), random_seed=random_seed,
                    test_fraction=test_fraction, cv_folds=cv_folds, algorithm="GroupShuffleSplit+GroupKFold_v1")
    if path.exists() or meta_path.exists():
        if not path.exists() or not meta_path.exists():
            raise ValueError("Incomplete saved splits; use a new run directory")
        saved = json.loads(meta_path.read_text())
        if saved.get("config") != expected or saved.get("sha256") != file_hash(path):
            raise ValueError("Stale/modified splits: manifest or configuration changed. Use a new run; do not search for a favorable test set.")
        return validate_splits(manifest, pd.read_csv(path), cv_folds)
    if not 0 < test_fraction < 1 or cv_folds < 2:
        raise ValueError("Need 0 < test_fraction < 1 and at least two CV folds")
    groups = manifest.split_group.to_numpy()
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=random_seed).split(manifest, groups=groups))
    if len(set(groups[dev])) < cv_folds:
        raise ValueError("Too few development groups for the requested CV folds")
    assignments = pd.DataFrame(dict(city_id=manifest.city_id, partition="development", fold=-1))
    assignments.loc[test, "partition"] = "test"
    for fold, (_, valid) in enumerate(GroupKFold(cv_folds).split(dev, groups=groups[dev])):
        assignments.loc[dev[valid], "fold"] = fold
    assignments = validate_splits(manifest, assignments, cv_folds)
    assignments.to_csv(path, index=False)
    write_json(meta_path, dict(config=expected, sha256=file_hash(path)))
    return assignments


def cv_indices(assignments):
    """Indices relative to the development matrix, never the test matrix."""
    folds = assignments.loc[assignments.partition == "development", "fold"].to_numpy()
    return [(np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)) for fold in sorted(set(folds))]


def partition_counts(manifest, assignments):
    table = manifest[["city_id", "split_group"]].merge(assignments, on="city_id")
    result = table.groupby("partition").agg(cities=("city_id", "size"), groups=("split_group", "nunique"))
    for fold in sorted(set(table.fold) - {-1}):
        valid = table[(table.partition == "development") & (table.fold == fold)]
        train = table[(table.partition == "development") & (table.fold != fold)]
        result.loc[f"cv_{fold}_validation"] = [len(valid), valid.split_group.nunique()]
        result.loc[f"cv_{fold}_train"] = [len(train), train.split_group.nunique()]
    return result.astype(int)
