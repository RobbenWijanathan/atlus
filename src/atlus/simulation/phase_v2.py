"""Post-hoc phase-offset diagnostic. Excluded from training and the locked panel."""

from concurrent.futures import ProcessPoolExecutor
import json
import shutil
import xml.etree.ElementTree as ET

from atlus.data import file_hash
from .audit_v2 import independent_scores, inputs, summary, telemetry, verify_raw
from .graph_v2 import from_catalog
from .replay_v2 import OUT, locate, panel
from .geometry import REPORT, table
from .sumo_v2 import simulate
from .tiles import catalog


def rotate(tree, node, movement):
    link = next(t for t in tree.iter("connection") if (t.get("from"), t.get("to")) == movement)
    if link.get("tl") != node:
        raise ValueError("Unexpected controller")
    idx = int(link.get("linkIndex"))
    prog = tree.find(f"tlLogic[@id='{node}']")
    phases = list(prog)
    k = next(i for i, p in enumerate(phases) if p.get("state")[idx] == "G")
    if k == 0 or len(phases) % 3 or k % 3:
        raise ValueError("Expected a distinct complete green group")
    prog[:] = phases[k:] + phases[:k]


def trial(sites):
    cell = next(c for c in panel() if c["city_id"] == "campinas__brazil" and c["policy"] == "SFA")
    source = locate(cell)
    graph = from_catalog(next(r for r in catalog() if r["city_id"] == cell["city_id"]))
    demand, routes, _, _ = inputs(source, cell, graph)
    case = "-".join(sites)
    folder = OUT / "diagnostics" / "campinas_phase" / case
    tree = ET.parse(source / "base.net.xml")
    for site in sites:
        rotate(tree, site, {"1770": ("e2778", "e2753"), "1850": ("e2925", "e2899")}[site])
    if not (folder / "run.json").exists():
        folder.mkdir(parents=True, exist_ok=False)
        for k in ("requests.csv", "routes.xml"):
            shutil.copyfile(source / k, folder / k)
        tree.write(folder / "base.net.xml", encoding="utf8", xml_declaration=True)
        simulate(folder, dict(**cell, diagnostic=case))
    if ET.tostring(tree.getroot()) != ET.tostring(ET.parse(folder / "base.net.xml").getroot()):
        raise ValueError("Different signal intervention")
    for k in ("requests.csv", "routes.xml", "drivers.xml", "sensors.xml"):
        if file_hash(folder / k) != file_hash(source / k):
            raise ValueError("Unmatched replay " + k)
    seconds = verify_raw(folder, cell)
    points = json.loads((folder / "run.json").read_bytes())["points"]
    counts = independent_scores(folder, cell, demand, routes, points)
    telemetry(folder, counts)
    trace = summary(folder, counts)
    trips = {
        t.get("id"): float(t.get("arrival"))
        for t in ET.parse(folder / "trips.xml").iter("tripinfo")
    }
    return dict(
        shifted=case,
        points=points,
        arrived=counts["arrived"],
        seconds=seconds,
        trip3024_arrival=trips["3024"],
        trip778_arrival=trips["778"],
        **trace,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(trial, [("1770",), ("1850",), ("1770", "1850")]))
    table(REPORT / "ann_v2_sentinel_phase.csv", rows)
    print(rows)
