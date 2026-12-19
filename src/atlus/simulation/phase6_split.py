"""Deterministic grouped allocation. All labels are development-only."""

from collections import Counter, defaultdict
import hashlib
import numpy as np


def tie(name):
    return hashlib.sha256(("atlus6a/61001/" + name).encode()).hexdigest()


def flags(rows):
    primary = [r for r in rows if r["profile"]]
    if not primary or len({(r["family"], r["real"]) for r in rows}) != 1:
        raise ValueError("Invalid group")
    return (
        any(r["severe"] for r in primary),
        any(r["standstill"] for r in primary),
        rows[0]["family"],
    )


def stratify(names, attrs, k):
    """Balance marginal event counts first. Reserve power for sparse families."""
    bins = [[] for _ in range(k)]
    counts = [Counter() for _ in bins]

    def tokens(g):
        e, s, f = attrs[g]
        return [("event", e), ("stall", s), ("family", f)]

    for g in sorted(names, key=lambda x: (not attrs[x][0], not attrs[x][1], attrs[x][2], tie(x))):

        def cost(i):
            c = counts[i]
            return tuple(c[t] for t in tokens(g)) + (len(bins[i]), tie(str(i) + g))

        i = min(range(k), key=cost)
        bins[i].append(g)
        counts[i].update(tokens(g))
    return bins


def split(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    attrs = {k: flags(v) for k, v in groups.items()}
    report = {}
    for real in (False, True):
        names = {g for g, v in groups.items() if v[0]["real"] == real}
        folds = stratify(names, attrs, 3)
        summary = []
        for i, assess in enumerate(folds):
            remaining = names - set(assess)
            # Roughly one sixth of the non-assessment groups. Preserve the last
            # positive for fitting if the available event count is only one.
            buckets = stratify(remaining, attrs, 6)

            def objective(b):
                costs = []
                for j in (0, 1):
                    n = sum(attrs[g][j] for g in remaining)
                    m = sum(attrs[g][j] for g in b)
                    costs.extend([int(n > 0 and n == m), int(n >= 2 and not m), abs(m - n / 6)])
                return (
                    int(len(b) < 2),
                    *costs,
                    abs(len(b) - len(remaining) / 6),
                    tie(str(i) + str(b)),
                )

            stop = set(min(buckets, key=objective))
            fit = remaining - stop
            if min(len(stop), len(fit), len(assess)) < 1 or (
                real and (len(fit) < 12 or len(stop) < 2 or len(assess) < 6)
            ):
                raise ValueError("Insufficient groups")
            roles = {}
            for role, members in [("assess", assess), ("stop", stop), ("fit", fit)]:
                roles[role] = dict(
                    groups=len(members),
                    severe=sum(attrs[g][0] for g in members),
                    standstill=sum(attrs[g][1] for g in members),
                    families=dict(sorted(Counter(attrs[g][2] for g in members).items())),
                )
                for g in members:
                    for row in groups[g]:
                        row["roles"][i] = role
            summary.append(roles)
        report["real" if real else "synthetic"] = summary
    if any(r["roles"].count("assess") != 1 or None in r["roles"] for r in rows):
        raise ValueError("Incomplete roles")
    return report


def targets(row, banks):
    """Keep individual outcomes and the original two-condition target order."""
    if len(banks) != (2 if row["profile"] else 1):
        raise ValueError("Missing load")
    samples = [sorted(x, key=lambda v: v["seed"]) for x in banks]
    seeds = [[x["seed"] for x in a] for a in samples]
    if not seeds[0] or any(s != seeds[0] or len(set(s)) != len(s) for s in seeds):
        raise ValueError("Unmatched seeds")
    rates = (125, 2000) if row["profile"] else (row["rate"],)
    for rate, items in zip(rates, samples):
        if any(x["load"] != rate for x in items):
            raise ValueError("Wrong load")
    mat = np.array([[[v["points"], v["completion"]] for v in a] for a in samples])
    if (
        not np.isfinite(mat).all()
        or (mat < 0).any()
        or (mat > 100).any()
        or (mat[:, :, 0] > mat[:, :, 1] + 1e-7).any()
    ):
        raise ValueError("Out-of-range targets")
    y = mat.mean(1) / 100
    stall = [v["state"] == "standstill" for v in samples[-1]]
    delta = mat[0, :, 1] - mat[-1, :, 1]
    severe = delta >= 10 - 1e-9
    row.update(
        y=(y if row["profile"] else y.repeat(2, 0)).tolist(),
        banks=len(seeds[0]),
        roles=[None] * 3,
        bank_ids=[[v["digest"] for v in a] for a in samples],
        seeds=seeds[0],
        standstill=any(stall),
        stall_frequency=float(np.mean(stall)),
        severe=bool(delta.mean() >= 10 - 1e-9) if row["profile"] else None,
        severe_frequency=float(severe.mean()) if row["profile"] else None,
        disagreement=bool(severe.any() and not severe.all()) if row["profile"] else None,
        cutoff_states=[v["state"] for v in samples[-1]],
    )
    return row
