"""Materialize one registered edit case. Static netconvert only, no SUMO traffic."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from .ann_v2_bundle import dump, sha
from .ann_v2_r3_edits import DEST, city_graphs, inherited, signatures, standalone
from .ann_v2_r3_pairs import load, rank
from .layout_demand_v2 import local_bank
from .layout_networks_v2 import OUTPUT, graph, layouts
from .layout_sumo_v2 import inputs, stage as stage_existing
from .net_v2 import convert
from .plan_inbound_v2 import REPORT, read
from .policy_v2 import realize
from .prepare_v2 import write_routes
from .routing_v2 import Bank, Position, Trip, assign
from .sumo_v2 import arguments, instruments
from .geometry import table


def locate(case):
    kind = case.split("|")[0]
    if kind not in ("synthetic", "city"):
        raise ValueError("Unknown study")
    rows = read(REPORT / f"ann_v2_r3_{kind}_cases.csv")
    found = [r for r in rows if r["case"] == case]
    if len(found) != 1:
        raise ValueError("Expected one registered development case")
    return found[0]


def load_case(row):
    key, name, b = row["parent"], row["edit"], int(row["bank"])
    layout = None
    if row["population"] == "city":
        folder = DEST / key
        manifest = load(folder / "pair.json")
        rec = manifest["identity"]
        source = next(
            r for r in read(Path("dataset/processed/city_manifest.csv")) if r["city_id"] == key
        )
        graphs, roads = city_graphs(dict(rec, graph=rec["graphs"]["parent"]), source)
        if roads != rec["roads"] or rec["edits"] != list(graphs):
            raise ValueError("City selection drift")
        parent, child = graphs["parent"], graphs[name]
        col = rec["edits"].index(name)
    else:
        folder = OUTPUT / key / "demand"
        manifest = load(folder / "demand.json")
        siblings = {
            r["edit"]: r for r in layouts() if r["role"] == "development" and r["parent"] == key
        }
        layout = siblings[name]
        parent = graph(siblings["parent"])
        child = parent if name == "parent" else graph(layout)
        col = manifest["edits"].index(name)
        if manifest["graphs"][col] != child.digest:
            raise ValueError("Synthetic sibling mismatch")
    info = manifest["banks"][b - 1]
    path = folder / f"bank{b}.npz"
    if (
        sha(path) != row["bank_sha256"]
        or info["sha256"] != row["bank_sha256"]
        or info["driver"] != int(row["driver"])
        or child.digest != row["graph"]
    ):
        raise ValueError("Different case inputs")
    with np.load(path) as f:
        return parent, child, col, info, dict(f), layout


def panel_bank(child, col, arrays, stream, panel):
    if panel == "matched":
        return local_bank(child, arrays, col), None
    if panel == "standalone":
        a = arrays["standalone"][col] if "standalone" in arrays else standalone(child, stream)
        if not np.array_equal(a[:, 5], arrays["times"]):
            raise ValueError("Departure mismatch")
        trips = tuple(
            Trip(Position(int(i), x), Position(int(j), y), d, int(t)) for i, x, j, y, d, t in a
        )
        return Bank(child.digest, trips), None
    if panel != "area":
        raise ValueError("Unknown journey panel")
    ids, offsets = arrays["area_roads"][:, col], arrays["area_offsets"][:, col]
    distance = np.linalg.norm(np.diff(arrays["area_xy"], axis=1)[:, 0], axis=1)
    walks = arrays["area_walk_m"][:, col].sum(1)
    times = arrays["area_times"]
    # Preserve original row numbers even for unsnappable requests.
    valid = np.flatnonzero((ids >= 0).all(1))
    trips = tuple(
        Trip(
            Position(int(ids[k, 0]), offsets[k, 0]),
            Position(int(ids[k, 1]), offsets[k, 1]),
            distance[k],
            int(times[k]),
        )
        for k in valid
    )
    return Bank(child.digest, trips), (valid, distance, walks, times)


def area_ledger(folder, area):
    valid, distance, walks, times = area
    routes = ET.parse(folder / "routes.xml")
    rows = read(folder / "requests.csv")
    by_id = {int(valid[int(row["id"])]): row for row in rows}
    for v in routes.getroot().findall("vehicle"):
        v.set("id", str(valid[int(v.get("id"))]))
    routes.write(folder / "routes.xml", encoding="utf8")
    ledger = []
    for i in range(len(distance)):
        row = by_id.get(
            i, dict(edge_from="", from_m="", edge_to="", to_m="", status="unsnappable", route_m="")
        )
        row.update(
            id=i,
            distance=distance[i],
            scheduled=int(times[i]),
            walk_seconds=walks[i] * 3.6 / 5 if i in by_id else "",
        )
        ledger.append(row)
    # The usual on-road scorer ignores walking. Require a separate area endpoint.
    table(folder / "area_requests.csv", ledger)
    (folder / "requests.csv").rename(folder / "accessible_only.csv")


def check_phases(parent, child, code, changed, signatures_new):
    with TemporaryDirectory() as tmp:
        _, before = convert(parent, realize(parent, code), tmp)

    def stable(g, phases):
        keys = signatures(g)
        return {
            (keys[int(i[1:])], keys[int(j[1:])]): v
            for (i, j), v in phases.items()
            if g.arcs[int(i[1:])].v not in changed
        }

    if stable(parent, before) != stable(child, signatures_new):
        raise ValueError("Inherited phase correspondence failed")


def materialize(row, panel, controls, folder):
    parent, g, col, info, arrays, layout = load_case(row)
    code, b = row["policy"], int(row["bank"])
    driver = int(row["driver"])
    if controls not in ("inherited", "regenerated"):
        raise ValueError("Unknown control contrast")
    if row["edit"] == "parent" and controls == "inherited":
        raise ValueError("Reuse the regenerated parent")
    result = dict(
        case=row,
        panel=panel,
        controls=controls,
        requests=4000,
        driver_seed=driver,
        simulation_arguments=arguments(driver),
    )
    if layout and controls == "regenerated" and panel == "matched":
        files, _ = inputs(layout, code, b)
        receipt = rank(
            sha(files["base.net.xml"]),
            row["bank_sha256"],
            driver,
            *[sha(files[k]) for k in ("drivers.xml", "requests.csv", "routes.xml", "sensors.xml")],
        )
        if receipt != row["matched_receipt"]:
            raise ValueError("Staged case changed")
        result["routed"] = stage_existing(layout, code, b, folder)
    else:
        folder.mkdir()
        policy = realize(g, code)
        if row["edit"] != "parent":
            fixed, changed = inherited(parent, g, code)
            result["changed_junctions"] = changed
            for attr in ("priorities", "speeds_kmh", "junctions", "movement_mask"):
                result[attr + "_differences"] = [
                    i
                    for i, (a, b0) in enumerate(zip(getattr(policy, attr), getattr(fixed, attr)))
                    if a != b0
                ]
            if controls == "inherited":
                policy = fixed
        stats, phases = convert(g, policy, folder)
        result["warnings"] = stats["warnings"]
        if controls == "inherited" and code.startswith("S"):
            check_phases(parent, g, code, changed, phases)
        bank, area = panel_bank(g, col, arrays, info["request"], panel)
        if not bank.trips:
            raise ValueError("No accessible journeys for this panel")
        ledger = assign(g, policy.movement_mask, bank)
        missing = write_routes(g, policy, bank, ledger, folder)
        result.update(
            routed=len(bank.trips) - missing, no_path=missing, unsnappable=4000 - len(bank.trips)
        )
        if area is not None:
            area_ledger(folder, area)
        instruments(folder, driver, 4000)
    result["files"] = {p.name: sha(p) for p in folder.iterdir() if p.is_file()}
    dump(folder / "r3.json", result)
    return result


def stage(case, dest, panel="matched", controls="regenerated"):
    row = locate(case)
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "input"
        result = materialize(row, panel, controls, folder)
        folder.rename(dest)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
    cli.add_argument("dest", type=Path)
    cli.add_argument("--panel", choices=("matched", "standalone", "area"), default="matched")
    cli.add_argument("--controls", choices=("regenerated", "inherited"), default="regenerated")
    result = stage(**vars(cli.parse_args()))
    print(result["routed"], "routed requests. No simulation executed.")
