"""City-weighted, paired development estimands. All matrices have district rows."""

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


def ratio(a, b):
    return float(a / b) if b else None


def corr(x, y, w):
    xc = x - w @ x
    yc = y - w @ y
    return ratio(w @ (xc * yc), np.sqrt((w @ xc**2) * (w @ yc**2)))


class Cities:
    def __init__(self, names):
        labels, idx, count = np.unique(names, return_inverse=True, return_counts=True)
        if len(labels) < 2:
            raise ValueError("Too few cities")
        self.n = len(labels)
        self.w = 1 / (self.n * count[idx])
        rng = np.random.default_rng(64071)
        draws = rng.integers(self.n, size=(10000, self.n))
        self.boot = np.column_stack([(draws == i).sum(1) for i in range(self.n)])[:, idx] * self.w
        self.names = list(names)

    def estimate(self, v):
        v = np.asarray(v, dtype=float)
        if v.ndim == 2:
            v = v.mean(1)
        if v.shape != self.w.shape or not np.isfinite(v).all():
            raise ValueError("Unpaired statistic")
        return dict(mean=float(self.w @ v), ci=np.percentile(self.boot @ v, [2.5, 97.5]).tolist())

    def variation(self, y):
        # Conditional on fixed case inputs. Distinct seeds for every district.
        means = y.mean(1)
        n = y.shape[1]
        s = y.var(1, ddof=1)
        raw = self.w @ means**2 - (self.w @ means) ** 2
        bias = (self.w * (1 - self.w)) @ (s / n)
        signal = raw - bias
        # For each draw center the second moment with its own city mean.
        raw_boot = self.boot @ means**2 - (self.boot @ means) ** 2
        boot = raw_boot - (self.boot * (1 - self.boot)) @ (s / n)
        within = self.w @ s
        first, second = np.split(y, 2, axis=1)
        return dict(
            mean=self.estimate(y),
            within=self.estimate(s),
            observed_spread=float(raw),
            correction=float(bias),
            between=float(signal),
            between_ci=np.percentile(boot, [2.5, 97.5]).tolist(),
            repeat_correlation=corr(first.mean(1), second.mean(1), self.w),
            reliability={str(k): ratio(signal, signal + within / k) for k in (1, 2, 4, 8, 16)},
            split_mae=self.estimate(abs(first.mean(1) - second.mean(1))),
        )

    def residual(self, y, p):
        m = y.mean(1)
        error = p - m
        noise = y.var(1, ddof=1) / y.shape[1]
        return dict(
            mae=self.estimate(abs(error)),
            bias=self.estimate(error),
            mse=self.estimate(error**2),
            noise=self.estimate(noise),
            expected_mse=self.estimate(error**2 - noise),
            single_mse=self.estimate((p[:, None] - y) ** 2),
        )

    def event(self, y, p, prior):
        truth = y.ravel().astype(int)
        w = np.repeat(self.w / y.shape[1], y.shape[1])
        q = np.repeat(p, y.shape[1])
        if not (np.isin(y, [0, 1]).all() and np.all((q >= 0) & (q <= 1))):
            raise ValueError("Invalid probability")
        skill_loss = ((y - p[:, None]) ** 2).mean(1)
        ref_loss = ((y - prior[:, None]) ** 2).mean(1)
        valid = len(set(truth)) == 2
        pos = truth == 1
        flagged = q >= 0.2
        skill = 1 - (self.w @ skill_loss) / (self.w @ ref_loss) if self.w @ ref_loss else None
        return dict(
            **self.residual(y, p),
            positive=int(pos.sum()),
            count=len(pos),
            positive_cities=len({c for c, r in zip(self.names, y) if r.any()}),
            brier_skill=skill,
            gain=self.estimate(ref_loss - skill_loss),
            prior_brier=self.estimate(ref_loss),
            ap=float(average_precision_score(truth, q, sample_weight=w)) if valid else None,
            auc=float(roc_auc_score(truth, q, sample_weight=w)) if valid else None,
            tp=int((pos & flagged).sum()),
            fp=int((~pos & flagged).sum()),
            fn=int((pos & ~flagged).sum()),
            tn=int((~pos & ~flagged).sum()),
            recall=ratio(w @ (pos & flagged), w @ pos),
            precision=ratio(w @ (pos & flagged), w @ flagged),
        )


def sensitivity(cities, a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Missing pair")
    delta = b - a
    x, y = a.mean(1), b.mean(1)
    item = dict(
        original=cities.estimate(a),
        altered=cities.estimate(b),
        shift=cities.estimate(delta),
        absolute=cities.estimate(abs(delta)),
        mean_absolute_shift=cities.estimate(abs(y - x)),
        squared_mean_effect=cities.estimate(
            delta.mean(1) ** 2 - delta.var(1, ddof=1) / delta.shape[1]
        ),
        rank_correlation=corr(rankdata(x), rankdata(y), cities.w),
    )
    return item


def flip(cities, a, b):
    if not np.isin(a, [0.0, 1.0]).all() or not np.isin(b, [0.0, 1.0]).all():
        raise ValueError("Nonbinary")
    result = sensitivity(cities, a, b)
    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        result[str(i) + str(j)] = int(((a == i) & (b == j)).sum())
    result.update(
        introduced=cities.estimate((1 - a) * b),
        removed=cities.estimate(a * (1 - b)),
        independent_repeats=[cities.estimate(2 * x.var(1, ddof=1)) for x in (a, b)],
    )
    return result
