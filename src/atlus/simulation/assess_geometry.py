"""Validate the static ledgers and freeze G1 groups before dynamic evaluation."""

from collections import defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path

import numpy as np

from .geometry import BANDS, REPORT, ROOT, catalog, directness, norm, propose, table


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def digest(key):
    return sha256(("G1-split-1/" + key).encode()).hexdigest()


def groups(rows):
    # Union the existing metro groups and overlapping 20 km source frames.
    parent = {r["city_id"]: r["city_id"] for r in rows}

    def root(k):
        while k != parent[k]:
            k = parent[k]
        return k

    for a, b in combinations(rows, 2):
        lat = (a["lat"] + b["lat"]) / 2
        east = abs((a["lon"] - b["lon"] + 180) % 360 - 180) * 111.32 * math.cos(math.radians(lat))
        north = abs(a["lat"] - b["lat"]) * 111.32
        if a["split_group"] == b["split_group"] or (east < 20 and north < 20):
            i, j = sorted((root(a["city_id"]), root(b["city_id"])))
            parent[j] = i
    return {k: root(k) for k in parent}


def select(rows):
    metro = groups(rows)
    keys = sorted(set(metro.values()), key=digest)
    reserved = set(keys[: math.ceil(len(keys) * 0.2)])
    for r in rows:
        r["group"] = metro[r["city_id"]]
        r["split"] = "confirmation" if r["group"] in reserved else "development"
        r["pilot"] = False
        r["stratum"] = ""
    dev = sorted(
        [r for r in rows if r["split"] == "development"],
        key=lambda r: (r["coverage"], r["city_id"]),
    )
    used = set()
    for label, third in zip(("low", "medium", "high"), np.array_split(dev, 3)):
        ordered = sorted(third, key=lambda r: (r["physical_km"], r["city_id"]))
        for density, half in zip(("lower", "upper"), np.array_split(ordered, 2)):
            selected = 0
            for r in sorted(half, key=lambda r: (digest(r["group"]), digest(r["city_id"]))):
                r["stratum"] = label + "_" + density
                if selected < 4 and r["supported"] and r["group"] not in used:
                    r["pilot"] = True
                    used.add(r["group"])
                    selected += 1
            if selected < 4:
                raise ValueError("Insufficient development support in " + label + " " + density)
    return rows


def verify(r, ledger, xy):
    work = r["work"]
    n = len(xy)
    edge, offset, gap, d, path, keep = [
        ledger[work + "_" + key] for key in ("edge", "offset", "gap", "direct", "path", "eligible")
    ]
    valid = edge >= 0
    mapped = valid.all(axis=1)
    reached = np.isfinite(path)
    lo, hi = BANDS[work]
    if not (
        n == int(r["proposals"])
        and len(path) == n
        and np.array_equal(valid, np.isfinite(gap))
        and np.all(gap[valid] <= 500.000001)
        and np.all(offset[valid] >= 0)
        and np.all(offset[valid] <= ledger["length"][edge[valid]] + 1e-6)
        and np.all(~reached | mapped)
        and np.all(~keep | (mapped & (d >= lo) & (d < hi)))
        and np.sum(~mapped) == int(r["no_access"])
        and np.sum(mapped & ~reached) == int(r["disconnected"])
        and keep.sum() == int(r["accepted"])
        and (keep & ~reached).sum() == int(r["unreachable"])
    ):
        raise ValueError("Invalid request accounting " + str(r))
    area = directness(norm(xy[:, 0] - xy[:, 1]), path + gap.sum(axis=1))
    if not np.isclose(area.mean(), float(r["area_d"])):
        raise ValueError("Area score mismatch")
    means = []
    for x in range(lo, hi, 500):
        subset = keep & (d >= x) & (d < x + 500)
        if subset.any():
            means.append(directness(d[subset], path[subset]).mean())
    if len(means) == (hi - lo) // 500:
        if not np.isclose(np.mean(means), float(r["road_d"])):
            raise ValueError("Road score mismatch")
    elif r["road_d"]:
        raise ValueError("Missing stratum was scored")


def assess(folder):
    rows = catalog()
    pre = {r["city_id"]: r for r in read(REPORT / "geometry_preflight.csv")}
    by_city = defaultdict(list)
    records = read(folder / "static.csv")
    for r in records:
        by_city[r["city_id"]].append(r)
    if set(by_city) != {r["city_id"] for r in rows}:
        raise ValueError("Catalog mismatch")
    with np.load(folder / "proposals.npz") as data:
        banks = {work: data[work] for work in BANDS}
        for k, xy in banks.items():
            np.testing.assert_array_equal(xy, propose(k, 10000))
    summary = []
    for r in rows:
        city = r["city_id"]
        group = by_city[city]
        if [x["work"] for x in group] != list(BANDS):
            raise ValueError("Workload mismatch")
        with np.load(folder / (city + ".npz")) as ledger:
            if str(ledger["graph_sha256"]) != r["graph_sha256"]:
                raise ValueError("Source mismatch")
            for item in group:
                verify(item, ledger, banks[item["work"]])
        s = pre[city]
        summary.append(
            dict(
                city_id=city,
                lon=float(group[0]["lon"]),
                lat=float(group[0]["lat"]),
                split_group=r["split_group"],
                coverage=float(s["road_10km_500m"]),
                coverage_16km=float(s["road_16km_500m"]),
                extent_warning=float(s["min_extent_km"]) < 5,
                physical_km=float(group[0]["physical_km"]),
                supported=all(x["weak_support"] == "False" for x in group),
                missing_bins=sum(not x["road_d"] for x in group),
                area_d=np.mean([float(x["area_d"]) for x in group]),
                road_d=np.mean([float(x["road_d"]) for x in group])
                if all(x["road_d"] for x in group)
                else None,
            )
        )
    select(summary)
    table(REPORT / "geometry_static.csv", records)
    table(REPORT / "geometry_cohort.csv", summary)
    print(
        len(summary),
        "cities",
        len(set(r["group"] for r in summary)),
        "groups",
        sum(r["split"] == "confirmation" for r in summary),
        "reserved cities",
        sum(r["pilot"] for r in summary),
        "pilot cities",
    )


if __name__ == "__main__":
    assess(ROOT / "geometry")
