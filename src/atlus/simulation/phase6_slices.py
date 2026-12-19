"""Summarize paired assessment slices. Keep auxiliary stress rows separate."""

import json
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from .phase6_evaluate import collect, groups, aggregate, Panel, ROOT, bootstrap, interval
from .r4p6_data import A


def run():
    p = Panel()
    results = {}
    scores = json.loads((A / "verified.json").read_bytes())
    width = np.array([r["width"] for r in p.rows])
    for k in "TNCG":
        y, q, _ = collect(p, k)
        result = results[k] = {}
        for real, name in [(True, "real"), (False, "synthetic")]:
            primary = (p.real == real) & p.profile
            slices = result[name] = {}
            by = groups(p, y, real)
            draws = bootstrap(p, by)
            order = sorted(by)
            errors = np.asarray(
                [[by[g][metric] for metric in ["service", "bias", "completion"]] for g in order]
            )
            pd = errors[draws]
            slices["p90_ci"] = np.percentile(
                np.percentile(pd[:, :, 0], 90, axis=1), [2.5, 97.5]
            ).tolist()
            slices["worst"] = sorted(by, key=lambda g: -by[g]["service"])[:5]
            slices["fold"] = [
                aggregate(groups(p, y, real, p.roles[:, i] == "assess")) for i in range(3)
            ]
            for w in np.unique(width[primary]):
                mask = primary & (width == w)
                idx = np.flatnonzero(mask)
                names = sorted(set(p.group[idx]))

                def ranks(load):
                    points = np.array(
                        [
                            [v[idx[p.group[idx] == g], load, 0].mean() for v in [p.y, y]]
                            for g in names
                        ]
                    )
                    return (
                        float(spearmanr(*points.T).statistic)
                        if len(points) > 1 and np.ptp(points, 0).min() > 0
                        else None
                    )

                slices[str(w)] = dict(
                    metrics=aggregate(groups(p, y, real, mask)), rank=[ranks(j) for j in (0, 1)]
                )
            flags = defaultdict(int)
            for i in np.flatnonzero(primary):
                low, high = p.rows[i]["bank_ids"]
                for a, b in zip(low, high, strict=True):
                    positive = (
                        scores[a]["completion"] - scores[b]["completion"] >= 10 - 1e-9
                        or scores[b]["state"] == "standstill"
                    )
                    warning = bool(q[i].max() >= 0.2)
                    flags[("t" if positive == warning else "f") + ("p" if warning else "n")] += 1
            slices["warning_or_counts"] = dict(flags)
            if not real:
                pairs = np.flatnonzero(primary).reshape(-1, 2)
                by_edit = defaultdict(list)
                for i, j in pairs:
                    a, b = p.rows[i], p.rows[j]
                    for load in range(2):
                        delta = y[j, load, 0] - y[i, load, 0]
                        actual = 100 * (p.y[j, load, 0] - p.y[i, load, 0])
                        values = np.array(
                            [
                                scores[v]["points"] - scores[u]["points"]
                                for u, v in zip(
                                    a["bank_ids"][load], b["bank_ids"][load], strict=True
                                )
                            ]
                        )
                        ok = abs(actual) >= 0.5 and len(values) >= 2 and np.all(values * actual > 0)
                        decided = ok and abs(delta) > 0.5
                        by_edit[a["group"]].append([ok, decided, decided and actual * delta > 0])
                e, d, c = np.mean([np.mean(v, axis=0) for v in by_edit.values()], axis=0)
                slices["directions"] = dict(
                    eligible=e, coverage=d / e, accuracy_on_decisions=c / d, accuracy_all=c / e
                )
        stress = defaultdict(lambda: defaultdict(list))
        for i in np.flatnonzero(~p.profile):
            r = p.rows[i]
            stress[str((r["work"], r["rate"], r["rule"]))][r["group"]].append(
                abs(y[i, 0] - 100 * p.y[i, 0])
            )
        result["auxiliary"] = {
            s: dict(n=len(g), mae=np.mean([np.mean(v, 0) for v in g.values()], 0).tolist())
            for s, g in stress.items()
        }
    (ROOT / "slices.json").write_text(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    run()
