"""Exploratory map-only ranking diagnostics. No fitted parameters or selected thresholds."""

import json
import numpy as np
from sklearn.metrics import roc_auc_score
from .phase6d_prepare import OUT, A, inventory, d, read, check, sha
from .phase6d_stats import Cities


def competing(incoming, load):
    # Sum of products of unordered, distinct approaches at a junction.
    mass = np.bincount(incoming, weights=load)
    squares = np.bincount(incoming, weights=load**2)
    return max(0.0, float(((mass**2 - squares) / 2).max()))


def predictors(g, x):
    arc = x["arc"].astype(float)
    v = np.array([a.v for a in g.arcs])
    u = np.array([a.u for a in g.arcs])
    np.testing.assert_array_equal(v[x["src"]], u[x["dst"]])
    np.testing.assert_allclose([a.length for a in g.arcs], arc[:, 0], rtol=1e-6)
    through = np.bincount(x["src"], weights=x["edge"][:, 7], minlength=len(v))
    return dict(
        peak=float(arc[:, 22].max()),
        exposure=float(arc[:, 23].max()),
        competing=competing(v, through),
    )


def auc(score, rate, city):
    # Ties get half credit, including a positive and a negative run in the same district.
    diff = score[:, None] - score[None, :]
    better = (diff > 0) + 0.5 * (diff == 0)

    def value(w):
        pos, neg = w * rate, w * (1 - rate)
        denominator = pos.sum(1) * neg.sum(1)
        valid = denominator > 0
        return ((pos[valid] @ better) * neg[valid]).sum(1) / denominator[valid]

    obs = value(city.w[None])
    reps = value(city.boot)
    return dict(
        auc=float(obs[0]) if len(obs) else None,
        ci=np.percentile(reps, [2.5, 97.5]).tolist() if len(reps) else None,
        undefined=10000 - len(reps),
    )


def run():
    profiles = read(OUT / "profiles.json")
    meta = {r["city"]: r for r in inventory() if r["role"] == "development"}
    panel = A.parent / "r4p6b/panel"
    hashes = read(panel / "index.json")["files"]
    results = []
    for r in profiles:
        if "freshbaseline" not in r:
            continue
        path = panel / "maps" / (r["key"] + ".npz")
        check(sha(path) == hashes[r["key"]], "Changed map")
        g, _ = d.connected(list(d.roads(meta[r["city"]])), float(r["width"]))
        check(g.digest == r["graph"], "Source drift")
        with np.load(path) as x:
            signals = predictors(g, x)
        results.append(
            dict(
                key=r["key"],
                city=r["city"],
                width=r["width"],
                **signals,
                GNN=r["G_stall"],
                history=np.mean([v[5] for v in r["oldbaseline"]]),
                rate=np.mean([v[5] for v in r["freshbaseline"]]),
            )
        )
    output = {}
    for w in [None, 2.5, 5.0]:
        subset = [r for r in results if w is None or r["width"] == w]
        city = Cities([r["city"] for r in subset])
        rate = np.array([r["rate"] for r in subset])
        values = {}
        for key in ["peak", "exposure", "competing", "GNN", "history"]:
            score = np.array([r[key] for r in subset])
            values[key] = auc(score, rate, city)
            y = np.array([int(j < 4 * v) for v in rate for j in range(4)])
            ref = roc_auc_score(y, np.repeat(score, 4), sample_weight=np.repeat(city.w, 4))
            np.testing.assert_allclose(values[key]["auc"], ref)
        output[str(w)] = values
        print(
            w,
            [(k, round(v["auc"], 3), np.round(v["ci"], 3).tolist()) for k, v in values.items()],
            flush=True,
        )
    (OUT / "proxies.json").write_text(
        json.dumps(dict(inputs=results, metrics=output), allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    run()
