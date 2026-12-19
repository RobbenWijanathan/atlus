"""Drawing-only traffic pressure signals. No accesses to outcomes or compiled simulator geometry."""

import numpy as np


def windows(v, data, schedule, half=None):
    """Compute the full assignment or one independently weighted half for sensitivity checks."""
    v = np.asarray(v, dtype=np.int64)
    n = len(v)
    src, dst = data["src"].astype("i8"), data["dst"].astype("i8")
    off = data["offsets"]
    path = data["path"].astype("i8")
    metres = data["dist"]
    length = data["arc"][:, 0]
    if len(schedule) != len(off) - 1 or off[-1] != len(path) or len(path) != len(metres):
        raise ValueError("Probe alignment")
    a, b = (0, len(schedule)) if half is None else (half * 1024, (half + 1) * 1024)
    if not 0 <= a < b <= len(schedule):
        raise ValueError("Probe slice")
    sl = slice(off[a], off[b])
    path, metres = path[sl], metres[sl]
    starts = off[a : b + 1] - off[a]
    owner = np.repeat(np.arange(b - a), np.diff(starts))
    if not len(path) or np.any(metres < -1e-6) or np.any(metres > length[path] + 1e-5):
        raise ValueError("Unsupported assignment")
    rate = 2000 / (b - a)
    cumulative = np.r_[0.0, np.cumsum(metres, dtype=float)]
    seconds = schedule[a:b][owner] + 0.09 * (cumulative[1:] - cumulative[starts[owner]])
    tick = np.floor(seconds / 10).astype("i8")
    if tick.min() < 0:
        raise ValueError("Early arrival")
    moving = np.r_[owner[1:] == owner[:-1], False]
    live, ix = np.unique(path, return_inverse=True)
    size = len(live)
    wt = np.bincount(ix, minlength=size) * rate
    ends = np.bincount(ix[~moving], minlength=size) * rate
    nxt = np.flatnonzero(moving)
    turns, rev = np.unique(path[nxt] * n + path[nxt + 1], return_inverse=True)
    keys = src * n + dst
    order = keys.argsort()
    edge = order[np.searchsorted(keys[order], turns)]
    if not np.array_equal(keys[edge], turns):
        raise ValueError("Unassigned turn")
    i, j = np.searchsorted(live, src[edge]), np.searchsorted(live, dst[edge])
    used = tick < 420

    def count(idx, t, rows, cols):
        return np.bincount(idx * cols + t, minlength=rows * cols).reshape(rows, cols) * rate

    ok = used[nxt]
    f = count(rev[ok], tick[nxt][ok] // 60, len(edge), 7)
    total = np.bincount(rev, minlength=len(edge)) * rate
    approach = moving & used
    req = count(ix[approach], tick[approach], size, 420)
    A = req.reshape(size, 7, 60).sum(2)
    end = ~moving & used
    D = count(ix[end], tick[end] // 60, size, 7)
    shares = (f + total[:, None] / 7) / (A + D + wt[:, None] / 7)[i]
    sums = np.zeros_like(A)
    np.add.at(sums, i, shares)
    if sums.max() > 1 + 1e-7:
        raise ValueError("Excess share")
    np.testing.assert_allclose(np.bincount(i, weights=total, minlength=size) + ends, wt)
    if half is None:
        np.testing.assert_allclose(wt, data["flow"][live])
        np.testing.assert_allclose(total, data["edge"][edge, 6])
    _, ids = np.unique(v[live], return_inverse=True)
    mass = np.zeros((ids.max() + 1, 420))
    np.add.at(mass, ids, req)
    other = np.maximum(0, mass[ids] - req)
    combined = np.zeros_like(A)
    np.add.at(combined, j, f)
    merge = np.maximum(0, combined[j] - f)
    peakmerge = np.zeros_like(A)
    np.maximum.at(peakmerge, i, merge)
    K = length[live, None] / 7.5
    fields = [
        A,
        D,
        other.reshape(size, 7, 60).sum(2),
        np.minimum(req, other).reshape(size, 7, 60).max(2),
        K,
        K < 1,
        K < 2,
        (A + D) == 0,
    ]
    # Run both headways together. A backlog may persist into a window without demand.
    h = np.array([2.0, 6.0])[:, None]
    queue = np.zeros((2, size))
    stats = np.empty((7, 2, 2, size))
    carry = np.zeros_like(A, dtype=bool)
    req, other = req.T.copy(), other.T.copy()
    for t in range(7):
        peak = queue.copy()
        carry[:, t] = (queue > 0).any(0)
        for m in range(60 * t, 60 * t + 60):
            want = queue + req[m]
            service = (10 / h) * want / np.maximum(want + other[m], 1e-20)
            queue = np.maximum(0.0, want - service)
            np.maximum(peak, queue, out=peak)
        stats[t] = np.stack([peak, queue], 1) / np.maximum(1, K.T)
    fields.extend(stats.reshape(7, 4, size).transpose(1, 2, 0))
    fields.append(np.arange(1, 8)[None, :] / 7)
    local = np.stack(np.broadcast_arrays(*fields), axis=-1)
    table = np.concatenate([local, peakmerge[:, :, None]], axis=-1)
    pooled = np.stack([np.average(table, axis=0, weights=wt), table.max(0)], axis=1).ravel()
    return dict(
        live=live.astype("i4"),
        move=edge.astype("i4"),
        upstream=i.astype("i4"),
        downstream=j.astype("i4"),
        window=local.astype("f"),
        route=wt.astype("f"),
        gate=np.stack([shares, f, merge], axis=-1).astype("f"),
        ready=carry | (A > 0),
        pooled=pooled.astype("f"),
        overflow=np.array((~used).sum()),
    )


def compile_windows(g, data, km, half=None):
    from .r4b_features import banks

    batches, _ = banks(float(km), "inbound")
    schedule = np.concatenate([o.scheduled for o in batches])
    u, v = np.array([(a.u, a.v) for a in g.arcs]).T
    np.testing.assert_array_equal(v[data["src"]], u[data["dst"]])
    np.testing.assert_allclose([a.length for a in g.arcs], data["arc"][:, 0], rtol=1e-6)
    return windows(v, data, schedule, half)
