"""R2 design audit of existing road supervision, with no model training."""

from pathlib import Path

import numpy as np

from .ann_v2_bundle import LOADS, POLICIES, check_auxiliary, dump, expected, open_bundle, sha

DATA = Path("dataset/outputs/simulation/catalog/ann_inbound_r1")
REPORT = Path("dataset/reports/mobility_data_pilot/ann_v2_r2_labels.json")


def paired(a, b):
    """Compare a single policy and map. Never convert an unvisited arc to a stop."""
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Expected matching road arrays")
    both = np.isfinite(a) & np.isfinite(b)
    if both.sum() < 2:
        raise ValueError("Insufficient common support")
    x, y = a[both].astype(float), b[both].astype(float)
    dx, dy = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(dx) * np.linalg.norm(dy)
    hot = (x > 0.8) | (y > 0.8)
    return dict(
        common_share=float(both.mean()),
        mae=float(np.abs(x - y).mean()),
        correlation=float(dx @ dy / scale) if scale else None,
        hot_jaccard=float(((x > 0.8) & (y > 0.8)).sum() / hot.sum()) if hot.any() else None,
        mse=float(np.mean((x - y) ** 2)),
        centered_mse=float((dx @ dx + dy @ dy) / (2 * len(x))),
    )


def summarize(rows):
    # Equal policy within map, map within group, then group.
    out = {}
    for k in rows[0][2]:
        by_group = {}
        for g, city, r in rows:
            if r[k] is not None:
                by_group.setdefault(g, {}).setdefault(city, []).append(r[k])
        if not by_group:
            raise ValueError("No valid pairs for " + k)
        means = [np.mean([np.mean(v) for v in cities.values()]) for cities in by_group.values()]
        out[k] = dict(
            value=float(np.mean(means)),
            groups=len(means),
            policies=sum(r[k] is not None for _, _, r in rows),
        )
    return out


def run():
    rows = open_bundle(DATA)
    if len(rows) != 102 or len({r["group"] for r in rows}) != 96:
        raise ValueError("Expected frozen development data")
    banks, drivers = [], []
    coverage = {str(q): [] for q in LOADS}
    cells = 0
    for r in rows:
        city, g = r["city"], r["group"]
        with np.load(DATA / city / "y.npz") as z:
            h = z["halted"]
        check_auxiliary(h, r["panel"], h.shape[-1])
        mask = expected(r["panel"])
        if not np.array_equal(mask, np.isfinite(h).any(-1)):
            raise ValueError("Missing planned road measurements")
        cells += int(mask.sum())
        for i in range(len(POLICIES)):
            for j, q in enumerate(LOADS):
                a = h[i, j, 0, 0]
                coverage[str(q)].append(
                    (
                        g,
                        city,
                        dict(
                            observed=float(np.isfinite(a).mean()),
                            hot_given_observed=float((a[np.isfinite(a)] > 0.8).mean()),
                        ),
                    )
                )
            banks.append((g, city, paired(h[i, 3, 0, 0], h[i, 3, 1, 0])))
            if r["panel"]:
                for bank in range(2):
                    drivers.append((g, city, paired(*h[i, 3, bank])))
    if (cells, len(banks), len(drivers)) != (4464, 816, 384):
        raise ValueError("Unexpected acquisition layout")
    dump(
        REPORT,
        dict(
            manifest=sha(DATA / "manifest.json"),
            cells=cells,
            first_bank_first_driver={k: summarize(v) for k, v in coverage.items()},
            bank_pairs=summarize(banks),
            driver_pairs=summarize(drivers),
        ),
    )


if __name__ == "__main__":
    run()
