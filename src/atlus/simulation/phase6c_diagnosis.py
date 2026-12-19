"""Exploratory diagnostics restricted to real development districts and their OOF predictions."""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import networkx as nx
from .phase6c_stalls import A, DEST, sha, read
from .r4p5_data import decode

B = A.parent / "r4p6b"
GPU = A.parent / "colab-v2/r4p6b/returned"


def predictions(rows, k):
    root = B / "fits" if k == "T" else GPU
    raw = np.full((len(rows), 4), np.nan)
    offset = np.zeros((len(rows), 2))
    for f in (1, 2, 3):
        folder = root / f"B{k}{f}-71"
        h = read(folder / "history.json")
        path = folder / "predictions.npz"
        if sha(path) != (h["files"][path.name] if k == "T" else h["predictions"]):
            raise ValueError("Prediction drift")
        with np.load(path) as z:
            ids = z["ids"]
            np.testing.assert_array_equal(
                ids, [i for i, r in enumerate(rows) if r["roles"][f - 1] == "assess"]
            )
            raw[ids] = z["raw"]
    for i, r in enumerate(rows):
        if r["real"]:
            with np.load(B / "panel/maps" / (r["key"] + ".npz")) as z:
                offset[i] = z["common"][[0, 2]]
    return 100 * decode(raw, offset, np.ones(len(rows)))


def decompose(y):
    # S = completion fraction * mean points per completed request.
    s, c = y.T
    if min(c) <= 0:
        raise ValueError("Undefined conditional utility")
    u = s / (c / 100)
    lost = (c[0] - c[1]) / 100 * u.mean()
    slow = c.mean() / 100 * (u[0] - u[1])
    np.testing.assert_allclose(lost + slow, s[0] - s[1], atol=1e-8)
    return dict(drop=s[0] - s[1], completion_term=lost, utility_term=slow)


def group_mean(data, weight, field):
    return float(np.average([r[field] for r in data], weights=weight))


def diagnostics():
    rows = read(B / "panel/index.json")["rows"]
    scores = read(A / "verified.json")
    preds = {k: predictions(rows, k) for k in "TNCG"}
    cases = []
    for i, r in enumerate(rows):
        if not r["real"]:
            continue
        profile = np.array(
            [
                [[scores[h][k] for k in ("points", "completion")] for h in ids]
                for ids in r["bank_ids"]
            ]
        )
        y = profile.mean(1)
        np.testing.assert_allclose(y, 100 * np.array(r["y"]))
        states = [scores[h]["state"] for h in r["bank_ids"][1]]
        event = states.count("standstill")
        row = dict(
            city=r["group"],
            width=r["width"],
            stalls=event,
            states=",".join(states),
            low=y[0, 0],
            high=y[1, 0],
            high_completion=y[1, 1],
            **decompose(y),
            low_spread=abs(np.diff(profile[0, :, 0])[0]),
            high_spread=abs(np.diff(profile[1, :, 0])[0]),
        )
        for k, v in preds.items():
            e = v[i] - y
            row.update(
                {
                    k + "_low": e[0, 0],
                    k + "_high": e[1, 0],
                    k + "_completion": e[1, 1],
                    k + "_drop_missed": e[1, 0] - e[0, 0],
                    k + "_abs": abs(e[1, 0]),
                    k + "_service": abs(e[:, 0]).mean(),
                }
            )
        cases.append(row)
    cities = sorted(set(r["city"] for r in cases))
    w = np.array([1 / len(cities) / sum(b["city"] == r["city"] for b in cases) for r in cases])
    np.testing.assert_allclose(w.sum(), 1)
    out = {}
    for label, mask in [
        ("all", np.ones(len(cases), bool)),
        ("any", [r["stalls"] > 0 for r in cases]),
        *[(str(j), [r["stalls"] == j for r in cases]) for j in range(3)],
    ]:
        chosen = [r for r, yes in zip(cases, mask) if yes]
        weights = w[mask]
        result = dict(
            profiles=len(chosen), cities=len(set(r["city"] for r in chosen)), weight=weights.sum()
        )
        for field in cases[0]:
            if field not in ("width", "city", "states", "stalls"):
                result[field] = group_mean(chosen, weights, field)
        for k in preds:
            result[k + "_fraction"] = (
                result[k + "_abs"] * weights.sum() / group_mean(cases, w, k + "_abs")
            )
        out[label] = result
    reference = read(B / "assessment-TNCGD.json")["domains"]["real"]["results"]
    for k in preds:
        np.testing.assert_allclose(out["all"][k + "_abs"], reference[k]["summary"]["high"])
        np.testing.assert_allclose(out["all"][k + "_service"], reference[k]["summary"]["service"])
    with (DEST / "districts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0])
        writer.writeheader()
        writer.writerows(cases)
    (DEST / "concentration.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    for key, r in out.items():
        print(
            key,
            r["profiles"],
            *(
                round(r[m], 3)
                for m in [
                    "weight",
                    "drop",
                    "completion_term",
                    "utility_term",
                    "high_spread",
                    "G_low",
                    "G_high",
                    "G_abs",
                    "G_fraction",
                ]
            ),
        )


def chains(frame, limit):
    vehicles = {v.get("id"): v for v in frame}
    graph = nx.DiGraph()
    graph.add_nodes_from(vehicles)
    for k, v in vehicles.items():
        leader = v.get("leaderID")
        if leader and float(v.get("leaderGap")) <= limit:
            if leader not in vehicles or leader == k:
                raise ValueError("Leader identity")
            graph.add_edge(k, leader)
    cycles = []
    linked = set()
    for component in nx.strongly_connected_components(graph):
        if len(component) < 2:
            continue
        root = min(component)
        chain = nx.ancestors(graph, root) | {root}
        if linked & chain:
            raise ValueError("Nonunique leader")
        linked.update(chain)
        cycles.append(
            dict(
                ids=sorted(component),
                size=len(component),
                feeding=len(chain),
                lanes=len(set(vehicles[i].get("lane") for i in component)),
                largest_gap=max(float(vehicles[i].get("leaderGap")) for i in component),
            )
        )
    return dict(active=len(frame), cycles=cycles, feeding=len(linked), linked=sorted(linked))


def inspect():
    frames = read(DEST / "frames.json")
    rows = read(A / "panel/index.json")["rows"]
    cases = []
    for r in rows:
        if not r["real"]:
            continue
        for h in r["bank_ids"][1]:
            if h not in frames:
                continue
            path = DEST / (h + ".xml")
            if sha(path) != frames[h]:
                raise ValueError("Frame drift")
            root = ET.parse(path).getroot()
            v = [
                {a.get("id"): (a.get("lane"), a.get("pos"), a.get("leaderID")) for a in t}
                for t in root
            ]
            moves = sum(any(f.get(i) != pos for f in v[:-1]) for i, pos in v[-1].items())
            item = dict(
                city=r["group"],
                width=r["width"],
                bank=h,
                active=len(v[-1]),
                changed=moves,
                peak_speed=max(float(a.get("speed")) for t in root for a in t),
            )
            for cutoff in (3, 10, 25):
                obs = [chains(t, cutoff) for t in root]
                shared = set.intersection(*(set(x["linked"]) for x in obs))
                last = obs[-1]
                stable = [
                    c
                    for c in last["cycles"]
                    if all(c["ids"] in [b["ids"] for b in x["cycles"]] for x in obs)
                ]
                item[str(cutoff)] = dict(
                    feeding=last["feeding"],
                    all_three=len(shared),
                    stable=stable,
                    cycle_count=len(last["cycles"]),
                )
            cases.append(item)
    if len(cases) != 16:
        raise ValueError("Incomplete diagnosis")
    (DEST / "chains.json").write_text(json.dumps(cases, indent=2))
    print(
        "active, changed, maximum speed",
        sum(r["active"] for r in cases),
        sum(r["changed"] for r in cases),
        max(r["peak_speed"] for r in cases),
    )
    for gap in ["3", "10", "25"]:
        print(
            gap, sum(bool(x[gap]["stable"]) for x in cases), sum(x[gap]["all_three"] for x in cases)
        )


if __name__ == "__main__":
    diagnostics()
    if (DEST / "frames.json").exists():
        inspect()
