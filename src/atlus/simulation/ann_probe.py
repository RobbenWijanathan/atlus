"""Exploratory map-held-out baselines for the reliability pilot. No feature selection."""

from collections import Counter
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.stats import spearmanr

from .assess_geometry import read
from .geometry import ROOT, REPORT, table


def features(city, static):
    # Only converter inputs and planned routes. Neither the SUMO results nor request outcomes.
    base = ROOT / "layer_a_range" / city
    edges = {
        e.get("id"): (e.get("to"), float(e.get("length")))
        for e in ET.parse(base / "edges.xml").findall("edge")
    }
    routes = [
        v.find("route").get("edges").split()
        for v in ET.parse(base / "inbound_1000_101" / "routes.xml").findall("vehicle")
    ]
    nodes = Counter(edges[e][0] for path in routes for e in path[:-1])
    lengths = np.array([edges[e][1] for path in routes for e in path[1:-1]])
    shares = np.array(list(nodes.values())) / sum(nodes.values())
    if not 0 < len(routes) <= 1000 or not len(lengths):
        raise ValueError(city)
    return dict(
        city_id=city,
        direct=float(static["road_d"]),
        log_km=math.log(float(static["physical_km"])),
        reach=len(routes) / 1000,
        turns=sum(nodes.values()) / len(routes),
        short=float(np.mean(lengths < 20)),
        busiest=max(nodes.values()) / len(routes),
        concentration=float(shares @ shares),
    )


def predict(x, y, groups, alpha=10.0):
    pred = np.empty(len(y))
    for g in np.unique(groups):
        test = groups == g
        train = x[~test]
        avg = train.mean(axis=0)
        sd = train.std(axis=0)
        sd[sd < 1e-10] = 1
        a = (train - avg) / sd
        b = y[~test]
        beta = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (b - b.mean()))
        pred[test] = b.mean() + (x[test] - avg) / sd @ beta
    return pred.clip(0, 100)


def run():
    pilot = {
        r["city_id"]: r["group"]
        for r in read(REPORT / "geometry_cohort.csv")
        if r["pilot"] == "True" and r["split"] == "development"
    }
    static = {
        r["city_id"]: r
        for r in read(REPORT / "geometry_static.csv")
        if r["work"] == "inbound" and r["city_id"] in pilot
    }
    targets = {
        (r["city_id"], r["metric"]): float(r["mean"])
        for r in read(REPORT / "reliability_estimates.csv")
    }
    ids = sorted(pilot)
    groups = np.array([pilot[c] for c in ids])
    if len(ids) != 24 or len(set(groups)) != 24:
        raise ValueError("Pilot mismatch")
    feats = [features(c, static[c]) for c in ids]
    table(REPORT / "ann_probe_inputs.csv", feats)
    results, detail = [], []
    for n in ("1000", "4000"):
        y = np.array([targets[c, n] for c in ids])
        base = None
        for label, cols in [
            ("mean", []),
            ("direct", ["direct"]),
            ("summary", ["direct", "log_km", "reach"]),
            ("routes", ["direct", "log_km", "reach", "turns", "short", "busiest", "concentration"]),
        ]:
            x = np.array([[r[k] for k in cols] for r in feats])
            p = predict(x, y, groups)
            results.append(
                dict(
                    load=n,
                    model=label,
                    mae=np.abs(p - y).mean(),
                    rmse=np.mean((p - y) ** 2) ** 0.5,
                    rho=spearmanr(p, y).statistic if cols else None,
                    wins_vs_mean=int(sum(abs(p - y) < abs(base - y))) if cols else None,
                )
            )
            if not cols:
                base = p
            detail.extend(
                dict(city_id=c, load=n, model=label, observed=t, predicted=v)
                for c, t, v in zip(ids, y, p)
            )
    table(REPORT / "ann_probe_predictions.csv", detail)
    table(REPORT / "ann_probe.csv", results)


if __name__ == "__main__":
    run()
