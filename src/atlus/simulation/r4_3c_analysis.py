"""Matched, equal-drawing sensitivity summaries. No policy selection by performance."""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET
import zipfile

from .r4_3c import (
    REPORT,
    SEEDS,
    GRID,
    MAPS,
    CROSS,
    EDITS,
    case,
    read,
    sha,
    table,
    dump,
    design,
    settings,
    digest,
)
from .r4_3c_audit import base, verifier, OUT

CONTRASTS = (
    ("PFA", "equal"),
    ("PHA", "PFA"),
    ("PFR", "PFA"),
    ("TFA", "PFA"),
    ("spaced", "PFA"),
    ("short", "spaced"),
    ("combined", "spaced"),
)
METRICS = ("points", "vehicle_points", "routed_pp", "completion_pp")


def comparisons():
    for w, maps, counts, tests in [
        ("inbound", MAPS, GRID, CONTRASTS),
        ("cross", CROSS, (125, 1000, 2000, 4000), CONTRASTS[4::2]),
    ]:
        for name, (a, b), n in product(maps, tests, counts):
            yield w, a + "-" + b, name, n, (name, a), (name, b)
    for name, (parent, _) in EDITS.items():
        for n in GRID:
            yield "inbound", "regenerate-keep", name, n, (name, "combined"), (name, "keep")
            for rule in ("keep", "combined"):
                yield "inbound", rule + "-parent", name, n, (name, rule), (parent, "combined")


def drivers(r):
    with zipfile.ZipFile(base(r) / (r["key"] + ".zip")) as z:
        return {
            v.get("id"): v.find("route").get("edges")
            for v in ET.fromstring(z.read("drivers.xml")).findall("vehicle")
        }


def reroutes(a, b):
    if not a.keys() <= b.keys():
        raise ValueError("Restricted routes added trips")
    return len(b) - len(a), sum(a[k] != b[k] for k in a)


def paired(index):
    pairs, changes = [], []
    for w, test, name, n, a, b in comparisons():
        for seed in SEEDS:
            x, y = (index[(*side, w, seed, n)] for side in (a, b))
            if x["direct_km"] != y["direct_km"] or x["km"] != y["km"]:
                raise ValueError("Mismatched requests")
            if x["graph"] == y["graph"] and x["mask"] != y["mask"]:
                lost, changed = reroutes(drivers(x), drivers(y))
                if lost != int(x["no_path"]) - int(y["no_path"]) + int(x["coincident"]) - int(
                    y["coincident"]
                ):
                    raise ValueError("Reroute accounting")
                changes.append(
                    dict(
                        workload=w,
                        test=test,
                        name=name,
                        offered=n,
                        seed=seed,
                        lost=lost,
                        changed=changed,
                        before=y["reversals"],
                        after=x["reversals"],
                    )
                )
            pairs.append(
                dict(
                    workload=w,
                    test=test,
                    name=name,
                    offered=n,
                    seed=seed,
                    first=x["key"],
                    second=y["key"],
                    alias=x["key"] == y["key"],
                    **{m: float(x[m]) - float(y[m]) for m in METRICS},
                )
            )
    return pairs, changes


def grouped(rows, columns):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in columns)].append(r)
    for key, items in groups.items():
        yield dict(zip(columns, key)), items


def means(rows):
    return {m: mean(x[m] for x in rows) for m in METRICS}


def summarize(pairs):
    cells, banks, summary = [], [], []
    for keys, rows in grouped(pairs, ("workload", "test", "name", "offered")):
        if sorted(x["seed"] for x in rows) != list(SEEDS):
            raise ValueError("Unbalanced banks")
        pts = [x["points"] for x in rows]
        cells.append(
            dict(
                **keys,
                **means(rows),
                low=min(pts),
                high=max(pts),
                alias=all(x["alias"] for x in rows),
            )
        )
    for keys, rows in grouped(pairs, ("workload", "test", "seed")):
        drawings = [means(group) for _, group in grouped(rows, ("name",))]
        banks.append(dict(**keys, **means(drawings)))
    for keys, rows in grouped(banks, ("workload", "test")):
        matches = [x for x in cells if all(x[k] == v for k, v in keys.items())]
        pts = [x["points"] for x in matches]
        summary.append(
            dict(
                **keys,
                **means(rows),
                bank_low=min(x["points"] for x in rows),
                bank_high=max(x["points"] for x in rows),
                cell_low=min(pts),
                cell_high=max(pts),
                cells=len(matches),
                aliases=sum(x["alias"] for x in matches),
                plus=sum(d >= 2 for d in pts),
                minus=sum(d <= -2 for d in pts),
            )
        )
    return cells, banks, summary


def main():
    plan = design()
    labels = {r["key"]: r for r in read(REPORT / "r4_3c_labels.csv")}
    if set(labels) != {r["key"] for r in plan}:
        raise ValueError("Incomplete audit")
    index, policies = {}, {}
    for r in plan:
        g, p, _ = case(r["name"], r["rule"])
        policies[r["controls"]] = settings(p)
        if digest(settings(p)) != r["controls"] or g.digest != r["graph"]:
            raise ValueError("Alias mismatch")
        index[r["name"], r["rule"], r["workload"], r["seed"], r["offered"]] = {
            **r,
            **labels[r["key"]],
        }
    pairs, changes = paired(index)
    cells, banks, summary = summarize(pairs)
    products = dict(pairs=pairs, reroutes=changes, cells=cells, banks=banks, summary=summary)
    for name, rows in products.items():
        table(REPORT / ("r4_3c_" + name + ".csv"), rows)
    dump(REPORT / "r4_3c_settings.json", policies)
    files = ["r4_3c_" + k + ".csv" for k in (*products, "plan", "labels", "controls", "rotation")]
    files.extend(("r4_3c_protocol.md", "r4_3c_settings.json"))
    unique = {r["key"]: r for r in plan}
    dump(
        REPORT / "r4_3c_manifest.json",
        dict(
            scope="synthetic_development",
            cells=len(plan),
            analysis=sha(Path(__file__)),
            audit=verifier(),
            rotation=sha(Path(__file__).with_name("r4_3c_rotation.py")),
            unique=len(unique),
            offered=sum(r["offered"] for r in unique.values()),
            new=sum(r["purpose"] == "3c" for r in unique.values()),
            new_offered=sum(r["offered"] for r in unique.values() if r["purpose"] == "3c"),
            totals={
                k: sum(int(r[k]) for r in labels.values())
                for k in (
                    "arrived",
                    "unfinished",
                    "not_inserted",
                    "coincident",
                    "no_path",
                    "unsnappable",
                    "conversion_warnings",
                )
            },
            files={k: sha(REPORT / k) for k in files},
        ),
    )


if __name__ == "__main__":
    main()
