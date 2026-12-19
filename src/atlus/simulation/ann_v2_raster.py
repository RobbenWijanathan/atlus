"""R1 raster. All coordinates are canonical frame metres, with east and north positive."""

import numpy as np

SIDE = 512
CHANNELS = 16
PIXELS = SIDE**2
VERSION = "inbound-raster-1"


def cells(points):
    ij = np.floor((points + 5000) * (SIDE / 10000)).astype(np.int64)
    valid = ((ij >= 0) & (ij < SIDE)).all(1)
    return valid, (SIDE - 1 - ij[valid, 1]) * SIDE + ij[valid, 0]


def geometry(x):
    """Split every straight segment at grid lines once, including both frame edges."""
    p, ptr = x["centerline"], x["shape_ptr"]
    if (
        len(ptr) != len(x["road"]) + 1
        or ptr[0] != 0
        or ptr[-1] != len(p)
        or (np.diff(ptr) < 2).any()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid directed centerlines")
    start = np.ones(len(p), bool)
    start[ptr[1:] - 1] = False
    road = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr) - 1)
    a = p[start].astype(float)
    delta = p[np.flatnonzero(start) + 1] - a
    length = np.linalg.norm(delta, axis=1)
    idx = np.arange(len(road))
    segments, params = [idx, idx], [np.zeros(len(idx)), np.ones(len(idx))]
    for point, d in zip(a.T, delta.T):
        left = (np.minimum(point, point + d) + 5000) * (SIDE / 10000)
        right = (np.maximum(point, point + d) + 5000) * (SIDE / 10000)
        first = np.clip(np.floor(left) + 1, 0, SIDE + 1).astype(int)
        end = np.clip(np.ceil(right), 0, SIDE + 1).astype(int)
        counts = np.maximum(0, end - first)
        refs = np.repeat(idx, counts)
        line = np.arange(len(refs)) + np.repeat(first - counts.cumsum() + counts, counts)
        segments.append(refs)
        params.append((line * (10000 / SIDE) - 5000 - point[refs]) / d[refs])
    segment = np.concatenate(segments)
    t = np.clip(np.concatenate(params), 0, 1)
    sort = np.lexsort((t, segment))
    segment, t = segment[sort], t[sort]
    keep = (np.diff(segment) == 0) & (np.diff(t) > 0)
    s = segment[:-1][keep]
    mid = ((t[:-1][keep] + t[1:][keep]) / 2)[:, None]
    valid, cell = cells(a[s] + mid * delta[s])
    metres = (length[s] * np.diff(t)[keep])[valid]
    s = s[valid]
    heading = (
        np.floor((np.arctan2(delta[s, 1], delta[s, 0]) + np.pi / 4) / (np.pi / 2)).astype(int) % 4
    )
    return road[s], cell, metres, heading, cells(x["xy"])[1]


def sparse(x, geom=None):
    """Unique flattened channel/pixel indices and values. Implicit zeros are training pixels."""
    ids, cell, metres, heading, nodes = geometry(x) if geom is None else geom
    r = x["road"][ids]
    m = x["movement"]
    valid, junction = cells(x["xy"][x["ends"][m[:, 0], 1]])
    t = x["turn"][valid]
    angle = np.arctan2(t[:, 0], t[:, 1])
    category = np.where(
        t[:, 2] > 0, 10, np.where(np.abs(angle) <= np.pi / 4, 7, np.where(angle > 0, 8, 9))
    )
    signal = t[:, 4] > 0
    keys, values = [], []

    def add(ch, where, value=1.0, denom=None):
        if not len(where):
            return
        key, index = np.unique(ch * PIXELS + where, return_inverse=True)
        weights = np.broadcast_to(value, where.shape).astype(float, copy=False)
        sums = np.bincount(index.ravel(), weights=weights)
        if denom is None:
            sums = np.log1p(sums)
        else:
            count = np.bincount(index.ravel(), weights=denom)
            sums = np.divide(sums, count, out=np.zeros_like(sums), where=count > 0)
        keys.append(key[sums != 0])
        values.append(sums[sums != 0])

    add(heading, cell, metres)
    add(4, cell, metres * (r[:, 16] != 0))
    add(5, cell, metres * r[:, 11])
    add(6, nodes)
    add(category, junction)
    add(11, cell, metres * r[:, 13], metres)
    add(12, cell, metres * r[:, 14], metres)
    add(13, junction[signal])
    add(14, junction[signal], t[signal, 11], np.ones(signal.sum()))
    add(15, cell, metres * r[:, -1])
    if not values:
        return np.empty(0, np.int32), np.empty(0, "f")
    vals = np.concatenate(values).astype("f")
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite raster")
    return np.concatenate(keys).astype(np.int32), vals


def rasterize(item):
    keys, values = sparse(item)
    image = np.zeros((CHANNELS, SIDE, SIDE), "f")
    image.ravel()[keys] = values
    return image


def batch_images(items):
    indices = np.concatenate(
        [x["pixels"].astype(np.int64) + i * CHANNELS * PIXELS for i, x in enumerate(items)]
    )
    return dict(pixels=indices, values=np.concatenate([x["values"] for x in items]))


def image_encoder():
    from torch import nn
    import torch

    class Residual(nn.Module):
        def __init__(self, a, b, stride):
            super().__init__()
            self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1, stride, bias=False)
            self.block = nn.Sequential(
                nn.Conv2d(a, b, 3, stride, 1, bias=False),
                nn.GroupNorm(4, b),
                nn.SiLU(),
                nn.Conv2d(b, b, 3, 1, 1, bias=False),
                nn.GroupNorm(4, b),
            )
            self.act = nn.SiLU()

        def forward(self, x):
            return self.act(self.skip(x) + self.block(x))

    class Pyramid(nn.Module):
        def forward(self, x):
            return torch.cat(
                [nn.functional.adaptive_avg_pool2d(x, n).flatten(1) for n in (1, 2, 4)], dim=1
            )

    return nn.Sequential(
        nn.Conv2d(CHANNELS, 16, 5, 2, 2, bias=False),
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        Residual(16, 16, 1),
        Residual(16, 24, 2),
        Residual(24, 40, 2),
        Residual(40, 64, 2),
        Pyramid(),
        nn.Linear(1344, 64),
        nn.SiLU(),
    )
