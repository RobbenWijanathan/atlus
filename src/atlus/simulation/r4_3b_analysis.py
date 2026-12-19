"""Phase 3B descriptive calibration. No held-out real or synthetic outcomes."""

from itertools import permutations
from pathlib import Path
from statistics import mean
import csv
import json
import io
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

from .r4_3b import (
    OUT,
    ROOT,
    REPORT,
    PROTOCOL,
    SEEDS,
    SQUARES,
    PATTERNS,
    design,
    schedule,
    sha,
    verifier,
    table,
    dump,
    graph,
    digest,
)
from .plan_inbound_v2 import read

AXES = ("offered", "area_rate", "lane_rate", "pressure")
MEASURES = (
    *AXES,
    "loss",
    "pending",
    "backlog_share",
    "points",
    "prefix_vehicle",
    "vehicle_points",
    "prefix_area",
    "access",
    "reach_given_access",
    "finish_given_route",
    "walk_loss",
)
STATES = ("arrived", "unfinished", "not_inserted", "coincident", "unsnappable", "no_path")


def audit(row, seen, tools):
    key = row["key"]
    saved = json.loads((OUT / (key + ".json")).read_bytes())
    x = saved["label"]
    path = ROOT / (key + ".zip")
    if saved["verifier"] != tools or x["key"] != key or sha(path) != x["archive_sha"]:
        raise ValueError("Stale checkpoint")
    n = row["offered"]
    if sum(x[k] for k in STATES) != n:
        raise ValueError("Request accounting")
    with zipfile.ZipFile(path) as z:
        drivers = ET.fromstring(z.read("drivers.xml")).findall("vehicle")
        ledger = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
    # Compare each smaller run to the actual longer streams, including driver order.
    for size in (125, 1000, 1250, 1500, 1750, 2000, 3000, 4000):
        if size > n:
            break
        identity = row["graph"], row["workload"], row["seed"], size
        signature = digest(
            [(v.attrib, v.find("route").get("edges")) for v in drivers if int(v.get("id")) < size]
        )
        if seen.setdefault(identity, signature) != signature:
            raise ValueError(("Changed route prefix", identity))
    routed = x["arrived"] + x["unfinished"] + x["not_inserted"]
    backlog = sum(
        r["status"] in ("unfinished", "not_inserted") or float(r["arrival"]) > 4200 for r in ledger
    )
    if (
        not routed
        or backlog != x["backlog_4200"]
        or abs(backlog / routed - x["backlog_share"]) > 1e-10
    ):
        raise ValueError("Fixed clock mismatch")
    length = sum(a.length for a in graph(row["name"]).arcs) / 1000
    if abs(x["direct_km"] / length - x["pressure"]) > 1e-9:
        raise ValueError("Exposure mismatch")
    return dict(
        **x,
        pending=(routed - x["arrived"]) / routed,
        area_rate=n / row["km"] ** 2,
        lane_rate=n / length,
        lane_km=length,
        offered=n,
    )


def panel(rows):
    tools = verifier()
    data, seen = {}, {}
    for r in rows:
        k = r["name"], r["rule"], r["workload"], r["seed"], r["offered"]
        data[k] = audit(r, seen, tools)
    for k, x in data.items():
        x["loss"] = data[(*k[:-1], 125)]["prefix_vehicle"] - x["prefix_vehicle"]
    return data


def aggregate(data, seeds):
    curves = {}
    for name, rule, w, loads in schedule():
        curve = []
        for n in loads:
            cells = [data[name, rule, w, s, n] for s in seeds]
            values = {k: mean(x[k] for x in cells) for k in MEASURES}
            curve.append(dict(name=name, rule=rule, workload=w, **values))
        curves[name, rule, w] = curve
    return curves


def hit(x):
    return x["loss"] >= 10 or x["pending"] >= 0.10


def bracket(curve):
    previous = 0
    for x in curve:
        if hit(x):
            return previous, x["offered"]
        previous = x["offered"]
    return previous, None


def screen(full, singles, omissions, earlier):
    rows = []
    for key, curve in full.items():
        name, rule, w = key
        lo, hi = bracket(curve)

        def cross(c):
            return bracket(c[key])[1] or ">" + str(curve[-1]["offered"])

        one = [cross(c) for c in singles]
        leave = [cross(c) for c in omissions]
        anchor = next(x for x in curve if x["offered"] == 2000)
        prior = earlier.get((name, rule)) if w == "inbound" else None
        rows.append(
            dict(
                name=name,
                rule=rule,
                workload=w,
                lower=lo,
                upper=hi,
                censored=hi is None,
                initial=hit(curve[0]),
                rebound=max([0] + [a["loss"] - b["loss"] for a, b in zip(curve, curve[1:])]),
                reversal=any(hit(a) and not hit(b) for a, b in zip(curve, curve[1:])),
                first_by_bank="|".join(map(str, one)),
                bank_agree=len(set(one)) == 1,
                first_omit_bank="|".join(map(str, leave)),
                stable=all(x == cross(full) for x in leave),
                loss2000=anchor["loss"],
                pending2000=anchor["pending"],
                stress2000=hit(anchor),
                earlier2000=prior,
                replicated=None if prior is None else hit(anchor) == prior,
            )
        )
    return rows


def interpolate(curve, axis, v):
    grid = [x[axis] for x in curve]
    if any(b <= a for a, b in zip(grid, grid[1:])):
        raise ValueError("Non-increasing exposure")
    if not grid[0] <= v <= grid[-1]:
        return None
    return float(np.interp(v, grid, [x["loss"] for x in curve]))


def transfer(curves, omit):
    rows = []
    for w in PATTERNS:
        for target, source in permutations(SQUARES, 2):
            for x in curves[target, "spaced", w]:
                if x["offered"] not in (1000, 2000):
                    continue
                errors = {}
                for axis in AXES:
                    y = interpolate(curves[source, "spaced", w], axis, x[axis])
                    errors[axis] = None if y is None else abs(y - x["loss"])
                rows.append(
                    dict(
                        omitted=omit,
                        workload=w,
                        target=target,
                        source=source,
                        test_count=x["offered"],
                        matched=None not in errors.values(),
                        **errors,
                    )
                )
    return rows


def summarize_transfer(rows):
    out = []
    for omit in (0, *SEEDS):
        for w in ("all", *PATTERNS):
            subset = [r for r in rows if r["omitted"] == omit and w in ("all", r["workload"])]
            common = [r for r in subset if r["matched"]]
            for axis in AXES:
                out.append(
                    dict(
                        omitted=omit,
                        workload=w,
                        axis=axis,
                        total=len(subset),
                        supported=sum(r[axis] is not None for r in subset),
                        matched=len(common),
                        mae=mean(r[axis] for r in common) if common else None,
                    )
                )
    return out


def eligible(rows, axis):
    index = {(r["omitted"], r["workload"], r["axis"]): r for r in rows}
    for omit, w in [(0, "all")] + [(s, "all") for s in SEEDS] + [(0, w) for w in PATTERNS]:
        a, b = (index[omit, w, k] for k in (axis, "offered"))
        if a["mae"] is None or a["mae"] > b["mae"]:
            return False
        if w == "all" and (
            a["matched"] * 2 < a["total"]
            or a["mae"] >= b["mae"]
            or (not omit and a["mae"] > 0.9 * b["mae"])
        ):
            return False
    return True


def edits(data):
    rows = []
    for name, r, w, loads in schedule():
        if name not in ("infill", "removal") or r == "SFA":
            continue
        base = "PFA" if r == "PFA" else "spaced"
        for n in loads:
            pairs = [(data[name, r, w, s, n], data["base", base, w, s, n]) for s in SEEDS]
            if any(a["direct_km"] != b["direct_km"] for a, b in pairs):
                raise ValueError("Mismatched edit journeys")
            delta = [a["points"] - b["points"] for a, b in pairs]
            rows.append(
                dict(
                    name=name,
                    rule=r,
                    workload=w,
                    offered=n,
                    mean=mean(delta),
                    low=min(delta),
                    high=max(delta),
                    **{str(s): d for s, d in zip(SEEDS, delta)},
                )
            )
    return rows


def main():
    rows = design()
    if read(REPORT / "r4_3b_plan.csv") != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("Changed design")
    data = panel(rows)
    earlier = {
        (r["name"], r["rule"]): r["first"] != ">2000" for r in read(REPORT / "r4_p3_screen.csv")
    }
    if len(earlier) != 15:
        raise ValueError("Missing prior screen")
    full = aggregate(data, SEEDS)
    singles = [aggregate(data, [s]) for s in SEEDS]
    omissions = [aggregate(data, [t for t in SEEDS if t != s]) for s in SEEDS]
    tests = transfer(full, 0)
    for seed, curves in zip(SEEDS, omissions):
        tests.extend(transfer(curves, seed))
    metrics = summarize_transfer(tests)
    products = dict(
        labels=list(data.values()),
        curves=[x for c in full.values() for x in c],
        screen=screen(full, singles, omissions, earlier),
        transfer=tests,
        normalization=metrics,
        edits=edits(data),
    )
    files = [PROTOCOL, REPORT / "r4_3b_plan.csv", REPORT / "r4_p3_screen.csv"]
    for name, values in products.items():
        path = REPORT / ("r4_3b_" + name + ".csv")
        table(path, values)
        files.append(path)
    manifest = dict(
        scope="synthetic_development",
        analysis=sha(Path(__file__)),
        verifier=verifier(),
        cases=len(data),
        offered=sum(x["offered"] for x in data.values()),
        counts={k: sum(x[k] for x in data.values()) for k in (*STATES, "conversion_warnings")},
        eligible_axes=[a for a in AXES[1:] if eligible(metrics, a)],
        files={p.name: sha(p) for p in files},
    )
    dump(REPORT / "r4_3b_manifest.json", manifest)
    print(manifest["counts"], manifest["eligible_axes"])


if __name__ == "__main__":
    main()
