"""Geometry-only duplicate screen. No outcomes, model features or fitted parameters."""

from collections import Counter
from itertools import combinations
from math import cos, radians
from pathlib import Path
import csv

import numpy as np
import shapely as sh
from scipy.ndimage import maximum_filter
from .equivalence_v2 import CACHE
from .geometry import table
from .plan_inbound_v2 import REPORT, SPLIT, read
from .tiles import catalog

RADIUS = 10.0
LIMIT = 0.90
CELL = 32.0


def load(row):
    with np.load(CACHE / (row["city_id"] + ".npz")) as z:
        if z["digest"].item() != row["graph"] or row["error"]:
            raise ValueError("Geometry cache changed or unavailable")
        return np.stack([z["start"], z["end"]], axis=1)


def lengths(lines):
    return np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)


def centered(lines):
    return lines - np.average(lines.mean(axis=1), axis=0, weights=lengths(lines))


def grid(lines):
    """Length mass by cell of piece midpoint. Every piece is <=20 m long."""
    size = lengths(lines)
    n = np.ceil(size / 20).astype(int)
    i = np.repeat(np.arange(len(n)), n)
    frac = (np.arange(len(i)) - (np.cumsum(n) - n)[i] + 0.5) / n[i]
    points = lines[i, 0] + frac[:, None] * (lines[i, 1] - lines[i, 0])
    cell = np.floor(points / CELL).astype(int)
    codes = cell[:, 0] * 1000000 + cell[:, 1]
    keys, inv = np.unique(codes, return_inverse=True)
    weights = np.bincount(inv, weights=(size / n)[i]) / size.sum()
    order = np.argsort(-weights)
    return np.column_stack(((keys + 500000) // 1000000, (keys + 500000) % 1000000 - 500000))[
        order
    ], weights[order]


def candidates(grids):
    """Upper bound for centroid-aligned coverage using 3x3 occupied cells.

    If any point of a piece lies within 10 m of a target piece, the two
    midpoints must be within 30 m. A missed cell rules out its full mass.
    """
    low = np.min([xy.min(axis=0) for xy, w in grids], axis=0)
    shape = np.max([xy.max(axis=0) for xy, w in grids], axis=0) - low + 1
    width = int(shape[1])
    masks = np.empty((int(np.prod(shape)), len(grids)), bool)
    offsets = []
    for j, (xy, w) in enumerate(grids):
        ids = (xy - low) @ np.array([width, 1])
        offsets.append(ids)
        active = np.zeros(tuple(shape), bool)
        active.ravel()[ids] = True
        masks[:, j] = maximum_filter(active, size=3, mode="constant").ravel()
    for i, (_, w) in enumerate(grids):
        possible = np.arange(i + 1, len(grids))
        missing = np.zeros(len(grids))
        for k in range(0, len(w), 256):
            if not len(possible):
                break
            sub = offsets[i][k : k + 256]
            hits = masks[sub[:, None], possible]
            missing[possible] += (w[k : k + 256, None] * (~hits)).sum(axis=0)
            possible = possible[missing[possible] <= 1 - LIMIT + 1e-10]
        for j in possible:
            if w.size and grids[j][1][masks[offsets[j], i]].sum() >= LIMIT - 1e-10:
                yield i, int(j)


def bounds(source, target):
    """Conservative lower and upper fractions within 10 m by adaptive bisection."""
    total = lengths(source).sum()
    index = sh.STRtree(sh.linestrings(target))
    inside = 0.0
    for depth in range(18):
        half = lengths(source) / 2
        mid = source.mean(axis=1)
        hits = index.query(sh.points(mid), predicate="dwithin", distance=RADIUS + half + 1e-8)[0]
        possible = np.unique(hits)
        if inside + 2 * half[possible].sum() < LIMIT * total - 1e-7:
            return inside / total, (inside + 2 * half[possible].sum()) / total
        small = possible[half[possible] < RADIUS - 1e-8]
        yes = np.unique(
            index.query(
                sh.points(mid[small]), predicate="dwithin", distance=RADIUS - half[small] - 1e-8
            )[0]
        )
        inside += 2 * half[small[yes]].sum()
        todo = np.setdiff1d(possible, small[yes])
        upper = inside + 2 * half[todo].sum()
        if inside > LIMIT * total + 1e-7 or not len(todo) or depth == 17 or len(todo) > 500000:
            return inside / total, upper / total
        source = np.concatenate(
            [np.stack([end, mid[todo]], axis=1) for end in (source[todo, 0], source[todo, 1])]
        )
    raise AssertionError()


def georef(a, b):
    """Both source projections in the same equirectangular frame."""
    lat = (float(a["lat"]) + float(b["lat"])) / 2
    scale = cos(radians(lat))
    delta_lon = (float(b["lon"]) - float(a["lon"]) + 180) % 360 - 180
    shift = np.array([delta_lon * scale, float(b["lat"]) - float(a["lat"])]) * 111320
    factors = [np.array([scale / cos(radians(float(r["lat"]))), 1.0]) for r in (a, b)]
    return factors[0], factors[1], shift


def screen(rows):
    boxes, grids = [], []
    for row in rows:
        lines = load(row)
        boxes.append((lines.min(axis=(0, 1)), lines.max(axis=(0, 1))))
        grids.append(grid(centered(lines)))
    pairs = []
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        s, t, d = georef(a, b)
        if (boxes[i][1] * s + RADIUS >= boxes[j][0] * t + d).all() and (
            boxes[j][1] * t + d + RADIUS >= boxes[i][0] * s
        ).all():
            pairs.append((i, j, "geographic"))
        if a["graph"] == b["graph"]:
            pairs.append((i, j, "identical"))
    pairs.extend((i, j, "centered") for i, j in candidates(grids))
    print(Counter(kind for i, j, kind in pairs), flush=True)
    results = []
    for i, j, kind in pairs:
        a, b = rows[i], rows[j]
        x, y = load(a), load(b)
        if kind == "geographic":
            s, t, d = georef(a, b)
            x, y = x * s, y * t + d
        else:
            x, y = centered(x), centered(y)
        lo, hi = bounds(x, y)
        other_lo, other_hi = bounds(y, x)
        same = a["group"] == b["group"]
        status = (
            "below"
            if min(hi, other_hi) < LIMIT - 1e-10
            else "over"
            if min(lo, other_lo) > LIMIT + 1e-10
            else "review"
        )
        if kind == "identical":
            status = "over"
        results.append(
            dict(
                a=a["city_id"],
                b=b["city_id"],
                role_a=a["role"],
                role_b=b["role"],
                same_group=int(same),
                alignment=kind,
                lower_a=lo,
                upper_a=hi,
                lower_b=other_lo,
                upper_b=other_hi,
                status=status,
                conflict=int(not same and status != "below"),
            )
        )
    return results


if __name__ == "__main__":
    rows = read(REPORT / "ann_v2_equivalence.csv")
    split = {r["city_id"]: r for r in read(SPLIT)}
    if (
        len(rows) != 342
        or {r["city_id"]: r["source"] for r in rows}
        != {r["city_id"]: r["graph_sha256"] for r in catalog()}
        or any(r[k] != split[r["city_id"]][k] for r in rows for k in ("role", "group"))
    ):
        raise ValueError("Geometry inventory mismatch")
    output = screen(rows)
    if output:
        table(REPORT / "ann_v2_overlaps.csv", output)
    counts = Counter(r["status"] for r in output)
    conflicts = [r for r in output if r["conflict"]]
    print(len(rows), len(rows) * (len(rows) - 1) // 2, counts, len(conflicts), "conflicts")
    if conflicts:
        raise SystemExit(1)
