"""Paired high-load development diagnostic. Run from the project root."""

import numpy as np, csv
from pathlib import Path

report = Path("dataset/reports/mobility_data_pilot")


def main():
    rows = list(csv.DictReader((report / "ann_gpu01_oof.csv").open()))
    with np.load(
        Path("dataset/outputs/simulation/catalog/ann_block_01") / "atlus_inbound_v1.npz"
    ) as f:
        mask = f["fold"] > 0
        ids = f["city"][mask]
        g = f["group"][mask]
        y = f["points"][mask, 1].mean(2)

    def pred(m):
        v = {
            r["city"]: float(r["predicted"])
            for r in rows
            if r["load"] == "4000" and r["model"] == m
        }
        return np.array([v[c] for c in ids])

    rng = np.random.default_rng(41)
    ix = rng.integers(48, size=(10000, 48))
    bw = rng.multinomial(5, [0.2] * 5, size=10000) / 5

    def losses(m):
        p = pred(m)
        err = (p - y.mean(1)) ** 2
        e = (p[None, :] - bw @ y.T) ** 2
        return np.array([err[g == k].mean() for k in np.unique(g)]), np.stack(
            [e[:, g == k].mean(1) for k in np.unique(g)], axis=1
        )

    def sample(v):
        return np.sqrt(v[ix].mean(1) if v.ndim == 1 else np.take_along_axis(v, ix, axis=1).mean(1))

    base, cross = losses("ridge_I1")
    for m in ["A2_I1", "A2_I0", "A1_I1", "A1_I0", "B0_mean", "ridge_I0"]:
        a, b = losses(m)
        print(
            m,
            "wins",
            sum(a < base),
            "delta",
            round(np.sqrt(a.mean()) - np.sqrt(base.mean()), 3),
            "95%",
            np.round(np.percentile(sample(a) - sample(base), [2.5, 97.5]), 3),
            "cross",
            np.round(np.percentile(sample(b) - sample(cross), [2.5, 97.5]), 3),
        )
        if m.startswith("A"):
            print(
                [round(np.sqrt(losses(m + "_seed" + str(i))[0].mean()), 3) for i in range(71, 74)]
            )


if __name__ == "__main__":
    main()
