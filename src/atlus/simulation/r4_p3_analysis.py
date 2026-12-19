"""Registered paired comparisons and descriptive calibration curves."""

from itertools import product
import json
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.stats import t

from .r4_p3 import BANKS, LOADS, CAL, EDIT, REPORT, ROOT, table, sha
from .r4_p3_data import DEST, read

PRIMARY = [
    ("infill", "SFA", "keep_flat"),
    ("infill", "spaced", "SFA"),
    ("removal", "SFA", "keep_flat"),
    ("removal", "SHA", "keep_hierarchy"),
]


def estimate(delta):
    x = np.asarray(delta, dtype=float)
    if x.shape != (8,) or not np.isfinite(x).all():
        raise ValueError("Expected eight paired banks")
    avg = x.mean()
    radius = t.ppf(0.975, 7) * x.std(ddof=1) / np.sqrt(8)
    null = np.asarray(list(product((-1, 1), repeat=8))) @ x / 8
    return dict(
        delta=avg,
        low=avg - radius,
        high=avg + radius,
        p=np.mean(abs(null) >= abs(avg) - 1e-12),
        holm=None,
    )


def holm(rows):
    largest = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        largest = max(largest, min(1.0, (len(rows) - i) * row["p"]))
        row["holm"] = largest


def controls(data):
    contrasts = [(n, a, n, b) for n, a, b in PRIMARY]
    contrasts.extend(("infill", a, "infill", "SFA") for a in ("spaced300", "S60"))
    for n in ("infill", "removal"):
        for a in EDIT[n]:
            b = "PFA" if a == "PFA" else "SHA" if a in ("SHA", "keep_hierarchy") else "SFA"
            contrasts.append((n, a, "base", b))
    pairs, effects = [], []
    for i, (n, a, m, b) in enumerate(contrasts):
        rows = []
        for seed in BANKS:
            x, y = data[n, a, seed, 125], data[m, b, seed, 125]
            if n == m and any(x[k] != y[k] for k in ("access", "reach_given_access", "direct_km")):
                raise ValueError("Mismatched access or routing")
            rows.append(
                dict(
                    first=n + "/" + a,
                    second=m + "/" + b,
                    seed=seed,
                    first_key=x["key"],
                    second_key=y["key"],
                    points=float(x["points"]) - float(y["points"]),
                    vehicle=float(x["vehicle_points"]) - float(y["vehicle_points"]),
                )
            )
        pairs.extend(rows)
        effects.append(
            dict(
                first=n + "/" + a,
                second=m + "/" + b,
                primary=i < len(PRIMARY),
                **estimate([r["points"] for r in rows]),
                vehicle=np.mean([r["vehicle"] for r in rows]),
            )
        )
    holm(effects[: len(PRIMARY)])
    table(REPORT / "r4_p3_pairs.csv", pairs)
    table(REPORT / "r4_p3_effects.csv", effects)


def crossing(curve):
    for row in curve:
        if row["loss"] >= 10 or row["incomplete"] >= 0.1:
            return row["offered"]
    return ">2000"


def calibrate(data):
    curves, summary = [], []
    for name in CAL:
        for rule in ("PFA", "spaced", "SFA") if name == "infill" else ("PFA", "spaced"):
            banks = []
            for seed in BANKS[:2]:
                ref = float(data[name, rule, seed, 125]["prefix_vehicle"])
                bank = []
                for n in LOADS:
                    row = data[name, rule, seed, n]
                    pending = int(row["unfinished"]) + int(row["not_inserted"])
                    bank.append(
                        dict(
                            loss=ref - float(row["prefix_vehicle"]),
                            incomplete=pending / (pending + int(row["arrived"])),
                            **{
                                k: float(row[k])
                                for k in (
                                    "prefix_vehicle",
                                    "prefix_area",
                                    "points",
                                    "access",
                                    "reach_given_access",
                                    "vehicle_points",
                                    "density",
                                    "pressure",
                                    "backlog_4200",
                                    "horizon",
                                    "finish_given_route",
                                )
                            },
                        )
                    )
                banks.append(bank)
            curve = []
            for i, n in enumerate(LOADS):
                avg = {k: np.mean([bank[i][k] for bank in banks]) for k in banks[0][i]}
                curve.append(dict(name=name, rule=rule, offered=n, **avg))
            curves.extend(curve)
            s1, s2 = [
                crossing([dict(offered=n, **r) for n, r in zip(LOADS, bank)]) for bank in banks
            ]
            summary.append(
                dict(
                    name=name,
                    rule=rule,
                    first=crossing(curve),
                    bank1=s1,
                    bank2=s2,
                    initial=curve[0]["prefix_vehicle"],
                    end_loss=curve[-1]["loss"],
                    end_pending=curve[-1]["incomplete"],
                    max_rebound=max(
                        0.0, max(a["loss"] - b["loss"] for a, b in zip(curve, curve[1:]))
                    ),
                )
            )
    table(REPORT / "r4_p3_curves.csv", curves)
    table(REPORT / "r4_p3_screen.csv", summary)


def audit_routes(data):
    seen = {}
    for (name, rule, seed, n), row in data.items():
        path = ROOT / (row["key"] + ".zip")
        if sha(path) != row["archive_sha"]:
            raise ValueError("Changed archive")
        with zipfile.ZipFile(path) as z:
            vehicles = ET.fromstring(z.read("drivers.xml")).findall("vehicle")
        for size in LOADS:
            if size > n:
                break
            routes = [
                (v.attrib, v.find("route").get("edges"))
                for v in vehicles
                if int(v.get("id")) < size
            ]
            if seen.setdefault((name, seed, size), routes) != routes:
                raise ValueError(("Vehicle or route mismatch", name, rule, seed, n, size))


def main():
    manifest = json.loads((DEST / "manifest.json").read_bytes())
    if any(sha(DEST / k) != v for k, v in manifest["files"].items()):
        raise ValueError("Dataset changed")
    inputs = {r["key"]: r for r in read(DEST / "inputs.csv")}
    labels = {r["key"]: r for r in read(DEST / "labels.csv")}
    data = {
        (r["name"], r["rule"], int(r["seed"]), int(r["offered"])): {
            **inputs[r["key"]],
            **labels[r["key"]],
        }
        for r in read(DEST / "lineage.csv")
    }
    if (
        len(data) != manifest["scenarios"]
        or len(labels) != len(inputs)
        or len(labels) != manifest["runs"]
    ):
        raise ValueError("Incomplete release")
    audit_routes(data)
    controls(data)
    calibrate(data)


if __name__ == "__main__":
    main()
