"""Check bank-one stopped roads against unseen bank-two trips in the R1 cohort."""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.stats import rankdata

from .ann_v2_failures import REPORT, DATA, PREFIX, POLICIES, require, write
from .ann_v2_bundle import open_bundle
from .replay_v2 import locate
from .evaluate_v2 import group_means


def gap(hit, done, strata):
    # Standardize within one map and policy. Use smaller arm counts for overlap.
    n = np.bincount(2 * strata + hit, minlength=2 * (strata.max() + 1)).reshape(-1, 2)
    totals = np.bincount(2 * strata + hit, weights=done, minlength=n.size).reshape(-1, 2)
    w = n.min(1)
    rate = totals / np.maximum(n, 1)
    return int(w.sum()), float(w @ (rate[:, 0] - rate[:, 1]) / max(1, w.sum()))


def check(row, p, hot, busy):
    city = row["city"]
    root = DATA.parent / "inbound_v2_01" / city / (p + "_q4000_b2_s1")
    rec = json.loads((root / "verified.json").read_bytes())
    folder = locate(rec["cell"]) if rec["inherited"] else root
    for name in ("outcomes.csv", "routes.xml"):
        require(
            hashlib.sha256((folder / name).read_bytes()).hexdigest() == rec["hashes"][name], name
        )
    with (folder / "outcomes.csv").open() as f:
        trips = {x["id"]: x for x in csv.DictReader(f)}
    require(len(trips) == 4000, "Missing requests")
    routes = {}
    for veh in ET.parse(folder / "routes.xml").getroot().findall("vehicle"):
        routes[veh.get("id")] = [int(e[1:]) for e in veh.find("route").get("edges").split()]
    require(
        set(routes) == {k for k, t in trips.items() if t["status"] != "no_path"}, "Path coverage"
    )
    legs = [trips[k] for k in routes]
    done = np.array([t["status"] == "arrived" for t in legs])
    utility = [
        min(1, max(0, (4 - float(t["elapsed"]) / (float(t["distance"]) * 0.0015)) / 3))
        for t in legs
        if t["status"] == "arrived"
    ]
    score = sum(utility) / 40
    np.testing.assert_allclose(score, rec["record"]["points"], atol=1e-6)
    with np.load(DATA / city / "y.npz") as y:
        np.testing.assert_allclose(
            score, y["labels"][POLICIES.index(p), 3, 1, 0, 0] * 100, atol=1e-6
        )
    length = np.array([len(v) for v in routes.values()])
    time = np.array([int(t["scheduled"]) for t in legs])
    strata = (length // 5) * 4 + time // 900
    info = dict(
        city=city,
        group=row["group"],
        policy=p,
        bank2=score,
        reachable=len(legs),
        completed=int(done.sum()),
        zero_credit_arrived=utility.count(0),
    )
    for name, mask in [("hot", hot), ("busy", busy)]:
        hit = np.array([any(mask[i] for i in path) for path in routes.values()])
        n, diff = gap(hit, done, strata)
        info.update(
            {
                name + "_hit": int(hit.sum()),
                name + "_hit_completed": int(done[hit].sum()),
                name + "_pairs": n,
                name + "_gap": diff if n else None,
            }
        )
    return info


def interval(a, b, ix):
    # Rank correlation on each resampled set of groups, accounting for ties.
    x, y = (rankdata(u[ix], axis=1) for u in (a, b))
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    return np.percentile(
        (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1)), [2.5, 97.5]
    ).tolist()


def summarize(cells, maps):
    g = np.array([r["group"] for r in maps])

    def col(k):
        return group_means(np.array([float(r[k]) for r in maps]), g)

    rng = np.random.default_rng(41)
    ix = rng.integers(0, len(set(g)), (10000, len(set(g))))
    out = {}
    for name in ("trees", "cnn", "road", "route"):
        err = col(name) - col("bank2")
        q = col("b1_hot")
        folds = col("fold")
        direction = []
        for f in range(1, 6):
            a = folds == f
            direction.append(float(np.corrcoef(rankdata(q[a]), rankdata(err[a]))[0, 1]))
        order = np.argsort(q)
        diff = err[order[-24:]] - err[order[:24]]
        out[name] = dict(
            rho95=interval(q, err, ix), fold_ranks=direction, upper_minus_lower_bias=diff.mean()
        )
    for p in ("PFA", "SFA"):
        sub = [r for r in cells if r["policy"] == p and min(r["hot_pairs"], r["busy_pairs"]) >= 50]
        gs = np.array([r["group"] for r in sub])
        contrasts = group_means(np.array([[r["hot_gap"], r["busy_gap"]] for r in sub]), gs)
        draws = contrasts[rng.integers(0, len(contrasts), (10000, len(contrasts)))].mean(1)
        out[p] = dict(
            maps=len(sub),
            groups=len(contrasts),
            gaps=contrasts.mean(0).tolist(),
            positive=int((contrasts[:, 0] > 0).sum()),
            gap95=np.percentile(draws[:, 0], [2.5, 97.5]).tolist(),
            delta95=np.percentile(draws[:, 0] - draws[:, 1], [2.5, 97.5]).tolist(),
        )
    return out


def run():
    rows = open_bundle(DATA)
    with (REPORT / (PREFIX + "_maps.csv")).open() as src:
        maps = list(csv.DictReader(src))
    require(
        len(rows) == 102
        and [r["city"] for r in rows] == [r["city"] for r in maps]
        and all(r["role"] == "development" for r in rows),
        "Development only",
    )
    cells = []
    for row in rows:
        root = DATA / row["city"]
        with np.load(root / "y.npz") as y, np.load(root / "x.npz") as x:
            links = y["halted"]
            for p in ("PFA", "SFA"):
                hot = links[POLICIES.index(p), 3, 0, 0] > 0.8
                busy = np.zeros_like(hot)
                busy[np.argsort(-x[p + "road"][:, -1], kind="stable")[: hot.sum()]] = True
                cells.append(check(row, p, hot, busy))
    write("_trips", cells)
    result = summarize(cells, maps)
    (REPORT / (PREFIX + "_trips.json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
