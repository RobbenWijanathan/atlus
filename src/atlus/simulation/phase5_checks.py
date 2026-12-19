"""Post-fit checks on development groups only."""

import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .r4p5_data import sha, decode


def directions(p):
    d = Path("dataset/reports/mobility_data_pilot")

    def rows(file):
        return list(csv.DictReader(file.read_text().splitlines()))

    points = {}
    for r in rows(d / "r4_3f_inventory.csv"):
        if r["category"] != "train":
            continue
        f = Path(r["folder"])
        if sha(f / "verified.json") != r["marker"]:
            raise ValueError("Marker drift")
        if (
            sha(f / "cases.csv")
            != json.loads((f / "verified.json").read_bytes())["files"]["cases.csv"]
        ):
            raise ValueError("Case drift")
        for x in rows(f / "cases.csv"):
            points[x["key"]] = float(x["points"])
    mask = {}
    for r in rows(d / "r4_3f_train_pairs.csv"):
        a, b = [
            np.array([points[k] for k in r[s + "_cases"].split("|")])
            for s in ("original", "edited")
        ]
        delta = b - a
        if abs(delta.mean() - float(r["delta"])) > 1e-7:
            raise ValueError("Reconstruction")
        mask[r["parent"]] = bool(
            len(a) > 1 and abs(delta.mean()) >= 0.5 and (np.all(delta > 0) or np.all(delta < 0))
        )
    pairs = {r["key"]: r for r in rows(d / "r4_3f_train_inputs.csv")}
    low = {
        (r["graph"], r["controls"], r["workload"], r["km"], r["radius"]): k
        for k, r in pairs.items()
        if r["offered"] == "125"
    }
    out = []
    for row in p.rows:
        if row["real"] or not row["profile"] or row["side"] != 0:
            continue
        r = pairs[row["key"]]
        key = low[r["graph"], r["controls"], r["workload"], r["km"], r["radius"]]
        out.append([mask[key], mask[row["key"]]])
    return np.array(out)


def accuracy(p, pred, eligible):
    ix = np.flatnonzero(~p.real & p.profile)
    real = 100 * (p.y[ix[1::2], :, 0] - p.y[ix[::2], :, 0])
    change = pred[ix[1::2], :, 0] - pred[ix[::2], :, 0]
    w = p.weights(ix)[::2, None]
    decide = eligible & (abs(change) > 0.5)
    n = float((decide * w).sum())
    total = float((eligible * w).sum())
    return dict(
        eligible=int(eligible.sum()),
        decided=int(decide.sum()),
        coverage=n / total if total else None,
        accuracy=float((decide * (change * real > 0) * w).sum() / n) if n else None,
    )


def swaps(p, key, root):
    import torch
    from .phase5_score import load

    records = []
    for fold in (1, 2, 3):
        folder = root / f"{key}{fold}-71"
        model, _ = load(folder, key)
        with np.load(folder / "predictions.npz") as z:
            ids = z["ids"]
            spatial = z["spatial"]
            raw = z["raw"]
        groups = defaultdict(lambda: defaultdict(list))
        for j, i in enumerate(ids):
            r = p.rows[i]
            if r["profile"]:
                groups[(r["real"], r["width"], r["work"], r["rule"])][r["group"]].append(j)
        for rep in range(20):
            rng = np.random.default_rng(501 + rep)
            pairs = []
            for bucket in groups.values():
                if len(bucket) < 2:
                    continue
                chosen = rng.permutation([v[rep % len(v)] for v in bucket.values()])
                pairs.extend(zip(chosen, np.roll(chosen, 1)))
            if not pairs:
                continue
            recipient, donor = np.array(pairs).T
            k = ids[recipient]
            with torch.no_grad():
                x = torch.tensor(p.x["B"][k])
                swapped = model(x, spatial=torch.tensor(spatial[donor])).mean(1).numpy()

            def project(a):
                return decode(a, p.b["B"][k], p.profile[k])[:, :, 0]

            a, b = project(raw[recipient]), project(swapped)
            truth = p.y[k, :, 0]
            for name, shift, change in zip(
                p.group[k], abs(a - b).mean(1), (abs(b - truth) - abs(a - truth)).mean(1)
            ):
                records.append((name, shift, change))
    names = sorted(set(x[0] for x in records))
    if not names:
        return dict(groups=0)
    effect = 100 * np.mean(
        [np.mean([r[1:] for r in records if r[0] == n], axis=0) for n in names], axis=0
    )
    return dict(
        groups=len(names),
        comparisons=len(records),
        shift=float(effect[0]),
        error_change=float(effect[1]),
    )
