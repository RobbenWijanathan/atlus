"""Diagnostics on the same planned paths. Never infer a wait from green share."""

import json
import csv
import gzip
from collections import Counter
import xml.etree.ElementTree as ET

import numpy as np

from .ann_v2_bundle import sha, dump
from .campaign_v2 import locate, validate_files
from .plan_inbound_v2 import REPORT
from .signal_cycle_v2 import OUT, frozen, report, reference_path
from .snapshot_v2 import require, reconstruct


def exposure(net, routefile):
    ids = {}
    for _, elt in ET.iterparse(net):
        if elt.tag == "connection" and elt.get("tl") and not elt.get("from").startswith(":"):
            arm = elt.get("from")
            require(ids.setdefault(arm, elt.get("tl")) == elt.get("tl"), "duplicate controller")
        elt.clear()
    visits = Counter()
    for _, elt in ET.iterparse(routefile):
        if elt.tag == "route":
            visits.update(e for e in elt.get("edges").split()[:-1] if e in ids)
        elt.clear()
    return ids, visits


def mismatch(path, ids, visits):
    """Fraction of planned approach visits that would have to move to match green splits."""
    demand = Counter()
    green = Counter()
    link = {}
    programs = {}
    for _, e in ET.iterparse(path):
        if e.tag == "tlLogic":
            programs[e.get("id")] = [
                (t.get("state"), int(t.get("duration"))) for t in e.findall("phase")
            ]
        if e.tag == "connection" and e.get("tl") and e.get("from") in ids:
            link[e.get("from")] = int(e.get("linkIndex"))
        if e.tag != "phase":
            e.clear()
    require(ids.keys() == link.keys(), "changed approach set")
    for arm, node in ids.items():
        demand[node] += visits[arm]
        green[arm] = sum(d for state, d in programs[node] if state[link[arm]] == "G")
    allocated = Counter()
    for arm, node in ids.items():
        allocated[node] += green[arm]
    gap = sum(abs(visits[a] - demand[v] * green[a] / allocated[v]) for a, v in ids.items())
    return gap / (2 * max(1, sum(visits.values())))


def stopped(path, arms):
    seconds = np.zeros(3)
    with gzip.open(path) as f:
        for _, elt in ET.iterparse(f):
            if elt.tag == "edge":
                road = elt.get("id")
                i = 0 if road in arms else (1 if road.startswith(":") else 2)
                seconds[i] += float(elt.get("waitingTime", 0))
            elt.clear()
    return seconds / 4000


def official(c):
    folder = reference_path(c)
    item = json.loads((folder / "verified.json").read_bytes())
    require(item["cell"] == c, "unmatched reference")
    return (locate(c) if item["inherited"] else folder), item


def diagnose(c):
    trial = OUT / c["city_id"]
    pair = json.loads((trial / "pair.json").read_bytes())
    r = pair["record"]
    ref, item = official(c)
    require(pair["reference"] == item["hashes"], "changed reference")
    arms, visits = exposure(ref / "base.net.xml", ref / "routes.xml")
    result = dict(
        city=r["city"],
        planned_crossings=sum(visits.values()) / 4000,
        approaches=len(arms),
        controllers=r["controllers"],
        arms=pair["arms"],
    )
    for label, folder, hashes in [("90", ref, item["hashes"]), ("60", trial, pair["hashes"])]:
        if not hashes:
            folder, hashes = ref, item["hashes"]
        result["split_gap" + label] = mismatch(folder / "base.net.xml", arms, visits)
        path = folder / "links.xml.gz"
        require(sha(path) == hashes["links.xml.gz"], "changed telemetry")
        on, inside, other = stopped(path, arms)
        result["approach" + label] = on
        result["network" + label] = on + inside + other
    return result


def priority(c, folder, ref_hashes):
    other = dict(c, policy="PFA")
    if not (reference_path(other) / "verified.json").exists():
        return {}
    raw, item = official(other)
    for key in ("routes.xml", "requests.csv", "drivers.xml", "sensors.xml"):
        require(item["hashes"][key] == ref_hashes[key], "different priority inputs")
    validate_files(raw, item["hashes"])
    arms, _ = exposure(folder / "base.net.xml", raw / "routes.xml")
    on, inside, other_edges = stopped(raw / "links.xml.gz", arms)
    r = item["record"]
    check = reconstruct(raw, 4000)
    require(
        abs(check["points"] - r["points"]) < 1e-7 and check["backlog"] == r["backlog"],
        "priority outcome",
    )
    return dict(
        serviceP=r["points"],
        backlogP=r["backlog"],
        stoppedP=r["standstill"],
        approachP=on,
        networkP=on + inside + other_edges,
    )


def compute(pairs):
    require(len(pairs) > 0, "no completed pairs")

    def series(k):
        return np.array([r[k] for r in pairs])

    result = dict(maps=len(pairs), no_ops=int(sum(not r["controllers"] for r in pairs)))
    for metric in ("service", "backlog", "stopped", "approach", "network"):
        a, b = (series(metric + k) for k in ("90", "60"))
        d = b - a
        result[metric] = dict(
            base=float(a.mean()),
            short=float(b.mean()),
            diff=float(d.mean()),
            median=float(np.median(d)),
            lower=int((d < 0).sum()),
            higher=int((d > 0).sum()),
            minimum=float(d.min()),
            maximum=float(d.max()),
        )
    arms = sum((Counter(r["arms"]) for r in pairs), Counter())
    result["approach_counts"] = dict(arms)
    matched = [r for r in pairs if "serviceP" in r]
    if matched:
        result["matched_priority"] = dict(maps=len(matched))
        for metric in ("service", "backlog", "stopped", "approach", "network"):
            result["matched_priority"][metric] = {
                arm: float(np.mean([r[metric + arm] for r in matched])) for arm in ("P", "90", "60")
            }
    d = series("service60") - series("service90")
    ix = np.random.default_rng(41).integers(len(d), size=(10000, len(d)))
    for metric in ("service", "backlog", "approach", "network"):
        change = series(metric + "60") - series(metric + "90")
        result[metric]["paired_resampling"] = np.percentile(
            change[ix].mean(1), [2.5, 97.5]
        ).tolist()
    result["service"]["mean_abs"] = float(np.abs(d).mean())
    if all("split_gap60" in r for r in pairs):
        result["split_gap"] = {k: float(series("split_gap" + k).mean()) for k in ("60", "90")}
    result["visits"] = float(series("planned_crossings").mean())
    return result


if __name__ == "__main__":
    jobs = frozen()
    report(jobs)
    pairs = []
    for c in jobs:
        folder = OUT / c["city_id"]
        if not (folder / "pair.json").exists():
            continue
        info = json.loads((folder / "pair.json").read_bytes())
        measures = diagnose(c)
        require(measures["city"] == c["city_id"], "foreign metrics")
        pairs.append({**info["record"], **measures, **priority(c, folder, info["reference"])})
    result = compute(pairs)
    with (REPORT / "ann_v2_cycle_measures.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in pairs for k in r)))
        writer.writeheader()
        writer.writerows(pairs)
    dump(REPORT / "ann_v2_cycle_measures.json", result)
    print(result)
