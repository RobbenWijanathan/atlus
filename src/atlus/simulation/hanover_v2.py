"""Post-hoc decomposition of the Hanover PFA to PFR contrast, outside the panel."""

from concurrent.futures import ProcessPoolExecutor
import json
import shutil
import xml.etree.ElementTree as ET

from atlus.data import file_hash
from .audit_v2 import independent_scores, inputs, require, summary, telemetry, verify_raw
from .geometry import REPORT, table
from .graph_v2 import from_catalog
from .plan_inbound_v2 import read
from .replay_v2 import OUT, locate, panel
from .sumo_v2 import simulate
from .tiles import catalog


def trial(use_detours):
    pair = {c["policy"]: c for c in panel() if c["city_id"] == "hanover__germany"}
    a, r = pair["PFA"], pair["PFR"]
    base, restricted = locate(a), locate(r)
    graph = from_catalog(next(x for x in catalog() if x["city_id"] == a["city_id"]))
    demand, old, _, _ = inputs(base, a, graph)
    paired, new, _, _ = inputs(restricted, r, graph)
    require(demand == paired and new.keys() <= old.keys(), "Demand mismatch")
    excluded = sorted(old.keys() - new.keys(), key=int)
    changed = [i for i in new if old[i] != new[i]]
    case = "detours" if use_detours else "original"
    folder = OUT / "diagnostics" / "hanover" / case
    donor = restricted if use_detours else base
    tree = ET.parse(donor / "routes.xml")
    for v in tree.findall("vehicle"):
        if v.get("id") in excluded:
            tree.getroot().remove(v)
    if not (folder / "run.json").exists():
        folder.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(base / "base.net.xml", folder / "base.net.xml")
        # Retain PFR eligibility and denominator in both counterfactual runs.
        shutil.copyfile(restricted / "requests.csv", folder / "requests.csv")
        (folder / "suppressed.txt").write_text("\n".join(excluded))
        tree.write(folder / "routes.xml", encoding="utf8")
        simulate(folder, dict(**a, diagnostic=case))
    require(
        file_hash(folder / "base.net.xml") == file_hash(base / "base.net.xml")
        and file_hash(folder / "requests.csv") == file_hash(restricted / "requests.csv")
        and (folder / "suppressed.txt").read_text().splitlines() == excluded,
        "Unmatched inputs",
    )
    drivers = ET.parse(donor / "drivers.xml")
    for v in drivers.findall("vehicle"):
        if v.get("id") in excluded:
            drivers.getroot().remove(v)
    require(
        ET.tostring(drivers.getroot()) == ET.tostring(ET.parse(folder / "drivers.xml").getroot()),
        "Unmatched drivers",
    )
    routes = new if use_detours else {k: old[k] for k in new}
    seconds = verify_raw(folder, a)
    points = json.loads((folder / "run.json").read_bytes())["points"]
    counts = independent_scores(folder, a, demand, routes, points)
    # The simulator's request file encodes PFR eligibility. Distinguish dropped
    # requests from structural disconnection and report the actual path lengths.
    lengths = {row["id"]: row["route_m"] for row in read(donor / "requests.csv")}
    ledger = read(folder / "outcomes.csv")
    for row in ledger:
        k = row["id"]
        if k in excluded:
            row["status"] = "suppressed"
        row["route_m"] = lengths[k] if k in routes else ""
    table(folder / "diagnostic_outcomes.csv", ledger)
    telemetry(folder, counts)
    return dict(
        routes=case,
        points=points,
        arrived=counts["arrived"],
        seconds=seconds,
        suppressed=len(excluded),
        rerouted=len(changed) if use_detours else 0,
        **summary(folder, counts),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(trial, [False, True]))
    table(REPORT / "ann_v2_sentinel_hanover.csv", rows)
    print(rows)
