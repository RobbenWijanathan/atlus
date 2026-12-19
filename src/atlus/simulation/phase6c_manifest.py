"""Synthetic reserve only. Project source ledgers onto identifiers and design fields."""

import csv
import io
import json
from pathlib import Path
import zipfile
from .phase6_campaign import read, freeze, sha, REPORT, records
from .r4p6_data import ROOT
from . import r4b_features as f

OUT = ROOT.parent / "r4p6c"
PIN = "ce735a4b3782c6f8ffedf82413949763c9416f3222e6108e8601a15876e2b364"
SIDES = ("parent", "child")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify():
    path = ROOT / "development_freeze.json"
    require(sha(path) == PIN, "Frozen release")
    for lock in (read(path)["files"], read(ROOT / "lock.json")):
        for name, h in lock.items():
            require(sha(Path(name)) == h, "Drift " + name)
    require(read(path)["gates"]["edit"]["development_candidate"] == "G", "Nomination")
    f.verify()


def graph(z, x):
    g = json.loads(z.read("validation/graphs/" + x["graph"] + ".json"))
    c = json.loads(z.read("validation/controls/" + x["controls"] + ".json"))
    require(g["digest"] == x["graph"] and 0 < len(g["arcs"]) <= 7592, "Unsupported graph")
    g.update(
        frame=f.Frame(**g["frame"]),
        roads=tuple(f.Road(**r) for r in g["roads"]),
        arcs=tuple(f.Arc(**a) for a in g["arcs"]),
    )
    return f.Graph(**g), c


def manifest():
    verify()
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(f.BUNDLE) as z:

        def rows(name):
            return list(csv.DictReader(io.StringIO(z.read("validation/" + name + ".csv").decode())))

        train = {x["graph"] for x in f.rows(z, "inputs")}
        bases = {x["base"] for x in f.rows(z, "pairs")}
        inputs = {x["key"]: x for x in rows("inputs")}
        by = {}
        for r in rows("pairs"):
            if (
                r["workload"] != "inbound"
                or r["rule"] != "PFA"
                or r["offered"] not in ("125", "2000")
            ):
                continue
            require(r["base"] not in bases and r["split"] == "validation", "Group leak")
            row = by.setdefault(
                r["group"], dict(base=r["base"], family=r["family"], edit=r["edit"])
            )
            for role, col in zip(SIDES, ("original_cases", "edited_cases")):
                x = inputs[r[role]]
                require(
                    x["graph"] not in train
                    and float(x["radius"]) == 500
                    and x["workload"] == "inbound"
                    and x["offered"] == r["offered"],
                    "Input overlap or scenario mismatch",
                )
                item = row.setdefault(role, {k: x[k] for k in ("graph", "controls", "km")})
                require(
                    all(item[k] == x[k] for k in ("graph", "controls", "km"))
                    and r["offered"] not in item,
                    "Unmatched loads",
                )
                item[r["offered"]] = r[col].split("|")
        for row in by.values():
            for role in SIDES:
                g, c = graph(z, row[role])
                require(
                    min(a.length for a in g.arcs) >= 0.1 and len(c["mask"]) == len(g.movements),
                    "Geometry",
                )
    require(len(by) == 76 and len({r["base"] for r in by.values()}) == 58, "Reserve counts")
    inventory = "r4_3f_inventory.csv"
    require(
        sha(REPORT / inventory) == read(REPORT / "r4_3f_manifest.json")["files"][inventory],
        "Inventory",
    )
    cases = {}
    for r in records(REPORT, inventory):
        if r["category"] != "validation":
            continue
        folder = Path(r["folder"])
        marker = folder / "verified.json"
        require(sha(marker) == r["marker"], "Source pin")
        pins = read(marker)
        require(sha(folder / "cases.csv") == pins["files"]["cases.csv"], "Case index")
        for x in records(folder, "cases.csv"):
            name = x["key"] + ".zip"
            require(
                x["key"] not in cases and pins.get("archives", pins["files"])[name] == x["archive"],
                "Duplicate",
            )
            cases[x["key"]] = dict(
                path=str(folder / name),
                digest=x["archive"],
                seed=int(x["seed"]),
                graph=x["graph"],
                controls=x["controls"],
                role=x["role"],
                width=float(x["km"]),
                load=int(x["offered"]),
                real=False,
            )
    jobs = []
    for group, row in by.items():
        for role in SIDES:
            x = row[role]
            for load in ("125", "2000"):
                picked = [cases[k] for k in x.pop(load)]
                require(
                    all(
                        j["load"] == int(load)
                        and j["role"] == role
                        and j["width"] == float(x["km"])
                        and j["graph"] == x["graph"]
                        and j["controls"] == x["controls"]
                        for j in picked
                    ),
                    "Join",
                )
                x[load] = [j["seed"] for j in picked]
                jobs.extend(dict(j, group=group) for j in picked)
            require(
                len(x["2000"]) in (2, 4)
                and len(set(x["2000"])) == len(x["2000"])
                and (
                    x["125"] == x["2000"] or (len(x["125"]) == 1 and set(x["125"]) < set(x["2000"]))
                ),
                "Seeds",
            )
        require(all(row["parent"][k] == row["child"][k] for k in ("125", "2000", "km")), "Pairing")
    require(len(jobs) == len({j["digest"] for j in jobs}) == 656, "Case count")
    freeze(
        OUT / "manifest.json",
        dict(
            groups=by,
            jobs=jobs,
            development=PIN,
            bundle=f.LOCK,
            seeds=[71, 173],
            estimators=["BG", "BT", "static", "zero"],
            loads=[125, 2000],
            endpoint="paired service change",
            bootstrap=61071,
            draws=10000,
        ),
    )
    print(len(by), len(jobs), sha(OUT / "manifest.json"))


if __name__ == "__main__":
    manifest()
