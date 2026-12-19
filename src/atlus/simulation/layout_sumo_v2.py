"""Validate synthetic SUMO inputs without running a traffic experiment."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from .ann_v2_bundle import POLICIES, sha, dump
from .experiment import binary, run
from .geometry import ROOT
from .layout_networks_v2 import layouts, OUTPUT
from .plan_inbound_v2 import REPORT
from .snapshot_v2 import require


def inputs(row, code, bank):
    require(code in POLICIES and bank in (1, 2), "unsupported control or bank")
    base = OUTPUT / row["parent"] / row["edit"]
    network = base / code
    routes = base / "routes"
    slot = code[-1] + str(bank)
    network_record = json.loads((network / "net.json").read_bytes())
    ready = json.loads((routes / "ready.json").read_bytes())
    demand = json.loads((base.parent / "demand" / "demand.json").read_bytes())
    require(
        ready["graph"] == row["graph"] == network_record["graph"]
        and network_record["policy"] == code
        and ready["banks"] == [b["sha256"] for b in demand["banks"]],
        "different case",
    )
    panel = next(r for r in ready["panels"] if r["mask"] == code[-1] and r["bank"] == bank)
    require(panel["driver_seed"] == demand["banks"][bank - 1]["driver"], "driver stream")
    files = {"base.net.xml": network / "base.net.xml"}
    require(sha(files["base.net.xml"]) == network_record["sha256"], "changed network")
    for key in ("drivers.xml", "requests.csv", "routes.xml", "sensors.xml"):
        files[key] = routes / slot / key
        require(sha(files[key]) == ready["files"][slot + "/" + key], "changed route file")
    return files, panel


def stage(row, code, bank, dest):
    """Produce a runnable case in a fresh directory. No output beside source evidence."""
    files, panel = inputs(row, code, bank)
    dest.mkdir(parents=True, exist_ok=False)
    for key, path in files.items():
        shutil.copyfile(path, dest / key)
    config = ET.Element("configuration")
    for section, options in {
        "input": {
            "net-file": "base.net.xml",
            "route-files": "drivers.xml",
            "additional-files": "sensors.xml",
        },
        "time": {"end": 7200},
        "processing": {"time-to-teleport": -1},
        "random_number": {"seed": panel["driver_seed"]},
        "output": {
            "summary-output": "summary.xml",
            "summary-output.period": 60,
            "tripinfo-output": "trips.xml",
            "tripinfo-output.write-unfinished": "true",
            "tripinfo-output.write-undeparted": "true",
            "statistic-output": "stats.xml",
            "precision": 6,
        },
        "report": {"no-step-log": "true", "xml-validation": "never"},
    }.items():
        sub = ET.SubElement(config, section)
        for key, value in options.items():
            ET.SubElement(sub, key, value=str(value))
    ET.ElementTree(config).write(dest / "case.sumocfg", encoding="utf8")
    dump(
        dest / "case.json",
        dict(
            layout=row,
            policy=code,
            bank=bank,
            panel=panel,
            inputs={k: sha(p) for k, p in files.items()},
        ),
    )
    return 4000 - panel["no_path"]


def check(row, code, bank):
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        folder = Path(tmp) / "load"
        expected = stage(row, code, bank, folder)
        try:
            perf = run(folder, "sumo", ["-c", "case.sumocfg", "--end", "1", "--route-steps", "0"])
        except Exception as exc:
            log = (folder / "sumo.log").read_text(encoding="utf8")[-500:]
            raise ValueError(log) from exc
        stats = ET.parse(folder / "stats.xml")
        vehicles = stats.find("vehicles")
        loaded = int(vehicles.get("loaded"))
        require(
            loaded == expected and float(stats.find("performance").get("end")) == 1,
            "load count or horizon",
        )
        require(
            int(stats.find("teleports").get("total"))
            == int(stats.find("safety").get("collisions"))
            == 0,
            "incident at startup",
        )
        return dict(
            parent=row["parent"],
            edit=row["edit"],
            graph=row["graph"],
            policy=code,
            bank=bank,
            loaded=loaded,
            inserted=int(vehicles.get("inserted")),
            no_path=4000 - loaded,
            warnings=perf["warnings"],
        )


def checks(rows):
    # One full-file load per drawing. Cover all controls on the first parent
    # of each family, alternating demand banks. No label is produced.
    for i, row in enumerate(rows):
        first = row["parent"].endswith("-sparse-low-1") and row["edit"] == "parent"
        for j in range(8) if first else [i % 8]:
            yield row, POLICIES[j], 1 + ((i // 8 + j) % 2)


def verify(rows):
    results = []
    queue = list(checks(rows))
    for row, code, bank in queue:
        root = OUTPUT / row["parent"] / row["edit"]
        proof = root / f"load-{code}-{bank}.json"
        if not (root / code / "net.json").exists() or not (root / "routes/ready.json").exists():
            continue
        digests = [
            sha(root / code / "net.json"),
            sha(root / "routes/ready.json"),
            sha(Path(__file__)),
        ]
        if not proof.is_file() or json.loads(proof.read_bytes())["version"] != digests:
            dump(proof, dict(version=digests, result=check(row, code, bank)))
        results.append(json.loads(proof.read_bytes())["result"])
        if len(results) % 60 == 0:
            print(len(results), "loads checked", flush=True)
    if results:
        with (REPORT / "ann_v2_layout_loads.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print(
        len(results),
        "of",
        len(queue),
        "load checks,",
        len({r["graph"] for r in results}),
        "drawings",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent")
    parser.add_argument("--edit", default="parent")
    parser.add_argument("--policy", choices=POLICIES, default="SFA")
    parser.add_argument("--bank", type=int, choices=(1, 2), default=1)
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    rows = layouts()
    config = json.loads((ROOT / "inbound_v2_01" / "design.json").read_bytes())
    require(sha(binary("sumo")) == config["binaries"]["sumo"], "different SUMO")
    if args.parent and args.dest:
        selected = next(r for r in rows if (r["parent"], r["edit"]) == (args.parent, args.edit))
        print(stage(selected, args.policy, args.bank, args.dest), "routed requests")
    elif args.parent or args.dest:
        parser.error("both --dest and --parent required for staging")
    else:
        verify(rows)
