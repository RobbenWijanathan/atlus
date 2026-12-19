"""Portable array schema. Only this module and the model code are needed at inference."""

from pathlib import Path
import hashlib
import json
import numpy as np

VERSION = "inbound-graph-1"
PROTOCOL = "d56d975e5dbd572cb0c553e21c22f76a9f6f936ea5d4b41f0c12c456572fe25a"
POLICIES = ("PFA", "PFR", "PHA", "PHR", "SFA", "SFR", "SHA", "SHR")
LOADS = (1000, 2000, 3000, 4000)
FIELDS = (
    "road",
    "movement",
    "turn",
    "conflicts",
    "paths",
    "path_ptr",
    "turns",
    "turn_ptr",
    "route",
    "context",
)
SHARED = ("xy", "ends", "centerline", "shape_ptr")


def check_assignment(rows):
    """Commitment to the city -> group, fold, order and panel in design.json."""
    keys = ("city", "group", "fold", "order", "panel")
    metadata = sorted([[r[k] for k in keys] for r in rows])
    encoded = json.dumps(metadata, separators=(",", ":")).encode()
    if (
        hashlib.sha256(encoded).hexdigest()
        != "8e4cc4600b6fae8de22ce6b56e97095aab4bbc3d7c94aa39e51e8a5eac3d42cf"
    ):
        raise ValueError("Changed development assignment")


def check_fields(keys):
    allowed = set(SHARED) | {p + k for p in POLICIES for k in FIELDS}
    if len(keys) != len(allowed) or set(keys) != allowed:
        raise ValueError("Unexpected or missing static feature")


def check_auxiliary(halted, panel, roads):
    mask = expected(panel)
    if (
        halted.shape != (*mask.shape, roads)
        or not np.isnan(halted[~mask]).all()
        or (halted < 0).any()
        or (halted > 1).any()
    ):
        raise ValueError("Invalid auxiliary target or unplanned run")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=1), encoding="utf8")
    tmp.replace(path)


def inputs(batch):
    """Only a single static drawing at reference flow 4,000. Demand enters the head."""
    if batch.context.shape != (1, 9) or batch.context[0, 0] != 1:
        raise ValueError("Expected one reference-flow graph")
    return {k: getattr(batch, k) for k in SHARED + FIELDS}


def expected(panel):
    mask = np.zeros((8, 4, 2, 2), bool)
    mask[:, :, 0, 0] = True
    mask[:, 3, 1, 0] = True
    if panel:
        mask[:, 3, :, 1] = True
    return mask


def check_labels(y, panel):
    mask = expected(panel)
    if (
        y.shape != (*mask.shape, 2)
        or not np.isfinite(y[mask]).all()
        or not np.isnan(y[~mask]).all()
        or np.any((y[mask] < 0) | (y[mask] > 1))
        or not np.isin(y[mask][:, 1], [0, 1]).all()
    ):
        raise ValueError("Incomplete or invalid target matrix")


def average(y):
    # Engines are nested in independent trip banks. Missing slots are by design.
    valid = np.isfinite(y)
    counts = valid.sum(axis=3)
    return (np.nansum(y, axis=3) / np.maximum(counts, 1)).sum(axis=2) / np.maximum(
        (counts > 0).sum(axis=2), 1
    )


def open_bundle(path, *, smoke=False):
    path = Path(path)
    info = json.loads((path / "manifest.json").read_bytes())
    rows = info["rows"]
    if (
        info["protocol"] != PROTOCOL
        or info["version"] != VERSION
        or info["policies"] != list(POLICIES)
        or info["loads"] != list(LOADS)
    ):
        raise ValueError("Different data protocol")
    groups = {}
    if len({r["city"] for r in rows}) != len(rows) or len({r["graph"] for r in rows}) != len(rows):
        raise ValueError("Duplicate inputs")
    if not smoke and info["complete"]:
        check_assignment(rows)
    for r in rows:
        if r["role"] != "development" or not 1 <= r["fold"] <= 5 or not 1 <= r["order"] <= 96:
            raise ValueError("Reserved or invalid split")
        if groups.setdefault(r["group"], (r["fold"], r["order"])) != (r["fold"], r["order"]):
            raise ValueError("Group leakage")
        for kind in ("x", "y"):
            if sha(path / r["city"] / (kind + ".npz")) != r[kind]:
                raise ValueError("Bundle checksum mismatch")
        with np.load(path / r["city"] / "x.npz") as f:
            check_fields(f.files)
            roads = len(f["ends"])
        with np.load(path / r["city"] / "y.npz") as f:
            if sorted(f.files) != ["halted", "labels"]:
                raise ValueError("Unexpected target schema")
            check_labels(f["labels"], r["panel"])
            check_auxiliary(f["halted"], r["panel"], roads)
    if not smoke and (
        not info["complete"]
        or len(rows) != 102
        or len(groups) != 96
        or sum(r["panel"] for r in rows) != 24
        or sorted(v[1] for v in groups.values()) != list(range(1, 97))
    ):
        raise ValueError("Full campaign required for experiments")
    return rows


def features(folder):
    with np.load(Path(folder) / "x.npz") as f:
        shared = {k: f[k] for k in SHARED}
        for p in POLICIES:
            yield dict(shared, **{k: f[p + k] for k in FIELDS})
