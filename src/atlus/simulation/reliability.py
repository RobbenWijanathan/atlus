"""Pre-specified nested measurement analysis. The independent sampling unit is a bank."""

from itertools import combinations
import numpy as np
from scipy.stats import spearmanr, t

from .assess_geometry import read
from .geometry import REPORT, table
from .repeat_inbound import BANKS, LOADS, engines


def components(y):
    a = np.asarray(y, float)
    if a.ndim != 2 or min(a.shape) < 2 or not np.isfinite(a).all():
        raise ValueError("Balanced finite repeats required")
    b, m = a.shape
    means = a.mean(axis=1)
    w = a.var(axis=1, ddof=1).mean()
    v = means.var(ddof=1)
    raw = v - w / m
    se = np.sqrt(v / b)
    half = t.ppf(0.975, b - 1) * se
    return dict(
        mean=a.mean(),
        within=w,
        bank_raw=raw,
        bank_nonnegative=max(raw, 0.0),
        bank_mean_var=v,
        se=se,
        half_width=half,
        lo=a.mean() - half,
        hi=a.mean() + half,
        meets_precision=int(half <= 2),
        minimum=a.min(),
        maximum=a.max(),
        mean_seed_gap=np.mean(np.ptp(a, axis=1)),
        max_seed_gap=np.max(np.ptp(a, axis=1)),
    )


def heldout_rmse(a):
    """Predict one held-out run with the mean of all other banks for its own city."""
    if a.ndim != 3 or min(a.shape) < 2:
        raise ValueError("Need multiple cities, banks and seeds")
    loo = (a.sum(axis=(1, 2))[:, None] - a.sum(axis=2)) / ((a.shape[1] - 1) * a.shape[2])
    return float(np.sqrt(np.mean((a - loo[:, :, None]) ** 2)))


def cohort_stats(a, static):
    # Dimensions are city x independent bank x engine.
    banks = a.mean(axis=2)
    ref = banks.mean(axis=1)
    pairs = [
        spearmanr(banks[:, i], banks[:, j]).statistic
        for i, j in combinations(range(banks.shape[1]), 2)
    ]
    leave = [
        spearmanr(ref, np.delete(banks, i, axis=1).mean(axis=1)).statistic
        for i in range(banks.shape[1])
    ]
    summaries = [components(y) for y in a]
    w = np.mean([s["within"] for s in summaries])
    raw = np.mean([s["bank_raw"] for s in summaries])
    # A pooled descriptive ratio, not an average of noisy city-specific ratios.
    return dict(
        median_half_width=np.median([s["half_width"] for s in summaries]),
        precise=sum(s["meets_precision"] for s in summaries),
        mean_within=w,
        mean_bank_raw=raw,
        engine_fraction=w / (w + max(raw, 0)) if w else 0,
        rms_label_se=np.sqrt(np.mean([s["se"] ** 2 for s in summaries])),
        heldout_run_rmse=heldout_rmse(a),
        rho_static=spearmanr(static, ref).statistic,
        rho_pair_min=min(pairs),
        rho_pair_median=np.median(pairs),
        rho_pair_max=max(pairs),
        rho_loo_min=min(leave),
        rho_loo_median=np.median(leave),
    )


def queue_contrasts(scores, backlog, threshold):
    """Exploratory within-bank associations. Backlog and points share a denominator."""
    if scores.shape != backlog.shape or scores.ndim != 3 or scores.shape[2] != 2:
        raise ValueError("Require two matched seeds per bank")
    gaps = np.abs(scores[:, :, 0] - scores[:, :, 1])
    split = (backlog[:, :, 0] >= threshold) != (backlog[:, :, 1] >= threshold)

    def median(x):
        return float(np.median(x)) if x.size else None

    denominator = np.square(gaps).sum()
    return dict(
        threshold=threshold,
        severe_runs=int((backlog >= threshold).sum()),
        discordant_pairs=int(split.sum()),
        concordant_pairs=int((~split).sum()),
        median_gap_discordant=median(gaps[split]),
        median_gap_concordant=median(gaps[~split]),
        discordant_ss_fraction=np.square(gaps[split]).sum() / denominator if denominator else None,
    )


def analyze(rows):
    static = {
        r["city_id"]: float(r["road_d"])
        for r in read(REPORT / "geometry_static.csv")
        if r["work"] == "inbound" and r["road_d"]
    }
    cities = sorted({r["city_id"] for r in rows})
    index = {(r["city_id"], int(r["load"]), int(r["bank"]), int(r["engine"])): r for r in rows}
    if len(cities) != 24 or len(index) != 480 or len(rows) != 480:
        raise ValueError("Not a complete matched pilot")

    def matrix(n, k):
        return np.array(
            [[[float(index[c, n, b, d][k]) for d in engines(b)] for b in BANKS] for c in cities]
        )

    stats, diagnostics, draws = [], [], []
    contrasts = []
    direct = [static[c] for c in cities]
    for n in LOADS:
        a = matrix(n, "points")
        backlog = matrix(n, "backlog")
        if not np.allclose(matrix(n, "active_7200"), n * backlog):
            raise ValueError("Backlog accounting")
        for i, c in enumerate(cities):
            for j, b in enumerate(BANKS):
                draws.append(
                    dict(
                        city_id=c,
                        load=n,
                        bank=b,
                        mean=a[i, j].mean(),
                        gap=abs(np.diff(a[i, j])[0]),
                        backlog=backlog[i, j].mean(),
                    )
                )
            stats.append(
                dict(
                    city_id=c,
                    metric=str(n),
                    **components(a[i]),
                    severe05=int((backlog[i] >= 0.05).sum()),
                    severe10=int((backlog[i] >= 0.1).sum()),
                    severe20=int((backlog[i] >= 0.2).sum()),
                    flat=int(matrix(n, "flat_final_30m")[i].sum()),
                )
            )
        contrasts.extend(dict(load=n, **queue_contrasts(a, backlog, z)) for z in (0.05, 0.1, 0.2))
        corrs = [spearmanr(direct, bank).statistic for bank in a.mean(axis=2).T]
        diagnostics.append(
            dict(
                load=n,
                **cohort_stats(a, direct),
                min_static_bank=min(corrs),
                max_static_bank=max(corrs),
            )
        )
    delta = matrix(LOADS[0], "common_points") - matrix(LOADS[1], "common_points")
    for c, y in zip(cities, delta):
        stats.append(dict(city_id=c, metric="paired_loss", **components(y)))
    table(REPORT / "reliability_estimates.csv", stats)
    table(REPORT / "reliability_banks.csv", draws)
    table(REPORT / "reliability_cohort.csv", diagnostics)
    table(REPORT / "reliability_queues.csv", contrasts)
    return stats, diagnostics


if __name__ == "__main__":
    estimates, cohort = analyze(read(REPORT / "reliability_runs.csv"))
    for row in cohort:
        print({k: round(float(v), 4) for k, v in row.items()})
    loss = [r for r in estimates if r["metric"] == "paired_loss"]
    print(
        "Median loss",
        np.median([r["mean"] for r in loss]),
        "lower > 5",
        sum(r["lo"] > 5 for r in loss),
    )
