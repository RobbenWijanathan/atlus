"""R3 feature-only adapters. No target, telemetry or identity in model inputs."""

import numpy as np
from .ann_v2_bundle import features
from .ann_v2_fast import combine, move
from .ann_v2_models import prepare
from .ann_v2_raster import geometry, sparse

BASE = {"vision": "cnn", "graph": "road"}


def prepare_policy(x, kind, *, geom=None):
    n = len(x["road"])
    if not n:
        raise ValueError("Empty road graph")
    if kind not in BASE:
        raise ValueError("Unknown R3 encoder")
    # Whitelist the arrays used by R1 normalization, raster and disjoint batching.
    keys = ("xy", "ends", "road", "turn", "movement", "conflicts", "route", "context")
    item = prepare({k: x[k] for k in keys}, raster=sparse(x, geom) if kind == "vision" else None)
    if kind == "graph":
        ptr, path = x["path_ptr"], x["paths"]
        if (
            ptr.shape != (4097,)
            or ptr.dtype.kind != "i"
            or ptr[0] != 0
            or np.any(np.diff(ptr) < 0)
            or ptr[-1] != len(path)
            or path.dtype.kind != "i"
            or path.ndim != 1
            or np.any(path < 0)
            or np.any(path >= n)
            or not np.array_equal(np.diff(ptr) == 0, x["route"][:, 2])
        ):
            raise ValueError("Invalid static probe paths")
        valid = np.diff(ptr) > 0
        first = path[ptr[:-1][valid]]
        last = path[ptr[1:][valid] - 1]
        # One row per routed request. Repeated pairs implicitly carry multiplicity.
        item["od"] = np.column_stack([first, last]).astype(np.int64)
        mid = x["xy"][x["ends"]].mean(axis=1)
        if not np.isfinite(mid).all():
            raise ValueError("Invalid road coordinates")
        cells = np.clip(np.floor((mid + 5000) / 1250) + 1, 0, 9).astype(np.int64)
        item["region"] = cells[:, 0] + 10 * cells[:, 1]
    return item


def policies(folder, kind):
    geom = None
    for x in features(folder):
        if kind == "vision" and geom is None:
            geom = geometry(x)
        yield prepare_policy(x, kind, geom=geom)


def batch(items, kind, device="cpu"):
    if not items:
        raise ValueError("Empty policy batch")
    data = combine(items, BASE[kind])
    if kind == "graph":
        offsets = np.cumsum([0, *data["roads"][:-1]])
        data["od"] = np.concatenate([x["od"] + off for off, x in zip(offsets, items)])
        data["region"] = np.concatenate([x["region"] for x in items])
        data["owner"] = np.repeat(np.arange(len(items), dtype=np.int64), data["roads"])
    return move(data, device)
