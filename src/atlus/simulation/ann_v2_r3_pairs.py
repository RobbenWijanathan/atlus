"""Freeze paired R3 cases without collecting outcomes. Never run SUMO."""

from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from .ann_v2_bundle import POLICIES, dump, sha
from .ann_v2_r3_edits import DEST, rank
from .geometry import table
from .layout_networks_v2 import OUTPUT, layouts
from .layout_demand_v2 import EDITS
from .plan_inbound_v2 import REPORT, read


def load(path):
    return json.loads(path.read_bytes())


def verify_bank(path, meta, width):
    if sha(path) != meta["sha256"]:
        raise ValueError("Changed demand bank")
    with np.load(path) as bank:
        if (
            bank["roads"].shape != (4000, width, 2)
            or np.any(bank["roads"] < 0)
            or not np.isfinite(bank["snapped"]).all()
            or not np.allclose(
                np.linalg.norm(np.diff(bank["snapped"], axis=1)[:, 0], axis=1),
                bank["distance"],
                rtol=0,
                atol=1e-7,
            )
        ):
            raise ValueError("Invalid matched bank")
        for name in ("times", "area_times"):
            if bank[name].shape != (4000,) or ((bank[name] < 0) | (bank[name] >= 3600)).any():
                raise ValueError("Invalid scheduled times")
        return (bank["area_roads"] >= 0).all(2)


def rows_for(family, key, edits, hashes, folder, banks, fold, receipts):
    rows = []
    for b, meta in enumerate(banks, 1):
        access = verify_bank(folder / f"bank{b}.npz", meta, len(edits))
        for j, (name, digest) in enumerate(zip(edits, hashes, strict=True)):
            for code in POLICIES:
                pair = f"{family}|{key}|{code}|{b}"
                rows.append(
                    dict(
                        case=pair + "|" + name,
                        parent_case=pair + "|parent",
                        population=family,
                        parent=key,
                        edit=name,
                        fold=fold,
                        policy=code,
                        bank=b,
                        driver=meta["driver"],
                        bank_sha256=meta["sha256"],
                        graph=digest,
                        matched_receipt=receipts.get((name, code, b), ""),
                        access_lost=int((access[:, 0] & ~access[:, j]).sum()),
                        access_gained=int((~access[:, 0] & access[:, j]).sum()),
                    )
                )
    return rows


def synthetic():
    families = defaultdict(dict)
    for row in layouts():
        if row["role"] == "development":
            families[row["parent"]][row["edit"]] = row["graph"]
    if len(families) != 48:
        raise ValueError("Development assignment changed")
    rows = []
    for key, graphs in families.items():
        folder = OUTPUT / key
        manifest = load(folder / "demand/demand.json")
        hashes = [graphs[k] for k in EDITS]
        if (
            manifest["graphs"] != hashes
            or manifest["edits"] != list(EDITS)
            or manifest["parent"] != key
            or len(manifest["banks"]) != 2
        ):
            raise ValueError("Different sibling group")
        banks = manifest["banks"]
        receipts = {}
        for name, digest in graphs.items():
            routes = folder / name / "routes"
            ready = load(routes / "ready.json")
            if ready["graph"] != digest or ready["banks"] != [x["sha256"] for x in banks]:
                raise ValueError("Wrong paired routes")
            for slot in ("A1", "A2", "R1", "R2"):
                for f in ("drivers.xml", "requests.csv", "routes.xml", "sensors.xml"):
                    if sha(routes / slot / f) != ready["files"][slot + "/" + f]:
                        raise ValueError("Changed staged route")
            for code in POLICIES:
                network = folder / name / code
                net = load(network / "net.json")
                if (
                    net["graph"] != digest
                    or net["policy"] != code
                    or sha(network / "base.net.xml") != net["sha256"]
                ):
                    raise ValueError("Wrong network")
                for b, meta in enumerate(banks, 1):
                    slot = code[-1] + str(b)
                    panel = next(
                        r for r in ready["panels"] if r["bank"] == b and r["mask"] == code[-1]
                    )
                    if panel["driver_seed"] != meta["driver"]:
                        raise ValueError("Wrong driver")
                    receipts[name, code, b] = rank(
                        net["sha256"],
                        meta["sha256"],
                        meta["driver"],
                        *[
                            ready["files"][slot + "/" + f]
                            for f in ("drivers.xml", "requests.csv", "routes.xml", "sensors.xml")
                        ],
                    )
        rows.extend(
            rows_for("synthetic", key, EDITS, hashes, folder / "demand", banks, "", receipts)
        )
    if len(rows) != 3840:
        raise ValueError("Incomplete synthetic preparation")
    return rows


def cities():
    rows = []
    for rec in read(REPORT / "ann_v2_r3_cities.csv"):
        if rec["edit"] != "parent":
            continue
        key = rec["city"]
        folder = DEST / key
        if sha(folder / "pair.json") != rec["pair_sha256"]:
            raise ValueError("Changed city assignments")
        data = load(folder / "pair.json")
        ids = data["identity"]
        if ids["city"] != key or ids["graphs"]["parent"] != rec["graph"]:
            raise ValueError("Unmatched parent")
        edits = ids["edits"]
        rows.extend(
            rows_for(
                "city",
                key,
                edits,
                [ids["graphs"][k] for k in edits],
                folder,
                data["banks"],
                int(rec["fold"]),
                {},
            )
        )
    if len({r["parent"] for r in rows}) != 20:
        raise ValueError("Incomplete city preparation")
    return rows


def freeze(kind):
    jobs = synthetic() if kind == "synthetic" else cities()
    jobs.sort(key=lambda r: rank("order-r3", r["case"]))
    keys = {r["case"] for r in jobs}
    if len(keys) != len(jobs) or any(r["parent_case"] not in keys for r in jobs):
        raise ValueError("Duplicate or unpaired case")
    path = REPORT / f"ann_v2_r3_{kind}_cases.csv"
    table(path, jobs)
    print(path, len(jobs), sha(path))


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("synthetic", "city"))
    freeze(cli.parse_args().kind)
