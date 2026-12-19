"""Compile all synthetic drawings under the inbound study's eight control settings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .ann_v2_bundle import POLICIES, sha, dump
from .designs_v2 import materialize, schedule
from .experiment import binary
from .geometry import ROOT
from .graph_v2 import Frame, compile_graph
from .net_v2 import convert
from .plan_inbound_v2 import REPORT
from .policy_v2 import realize
from .snapshot_v2 import require

INPUT = ROOT / "layouts_01"
OUTPUT = ROOT / "synthetic_inbound_01"
LAYOUT_HASH = "43f7ff8b7219c9aebb6fa20c7fddac0dc3cca90d24811f56eec5242ba75a3a6c"


def layouts():
    require(sha(INPUT / "manifest.json") == LAYOUT_HASH, "layout manifest")
    rows = json.loads((INPUT / "manifest.json").read_bytes())
    plans = {r["parent"]: r for r in schedule()}
    require(len(rows) == len({r["graph"] for r in rows}) == 360, "layout inventory")
    for row in rows:
        require(all(row[k] == v for k, v in plans[row["parent"]].items()), "layout assignment")
    return rows


def graph(row):
    record = json.loads((INPUT / (row["parent"] + ".json")).read_bytes())
    g = compile_graph(materialize(record, row["edit"]), Frame(half_m=record["half_m"]))
    require(g.digest == row["graph"], "changed layout")
    return g


def build(row):
    root = OUTPUT / row["parent"] / row["edit"]
    root.mkdir(parents=True, exist_ok=True)
    g = graph(row)
    failures = []
    signatures = {}
    for code in ("SFA", "SFR", "SHA", "SHR", "PFA", "PFR", "PHA", "PHR"):
        policy = realize(g, code)
        dest = root / code
        try:
            if dest.exists():
                meta = json.loads((dest / "net.json").read_bytes())
                require(
                    meta["graph"] == g.digest
                    and meta["policy"] == code
                    and sha(dest / "base.net.xml") == meta["sha256"],
                    "stale " + str(dest),
                )
                if code == "SFA":
                    from .net_v2 import audit_network

                    signatures = audit_network(g, policy, dest / "base.net.xml")
                continue
            with TemporaryDirectory(dir=root) as tmp:
                folder = Path(tmp) / code
                stats, phases = convert(g, policy, folder)
                if code == "SFA":
                    signatures = phases
                if code.startswith("S"):
                    require(all(signatures.get(k) == v for k, v in phases.items()), "phase drift")
                net = folder / "base.net.xml"
                meta = dict(
                    graph=g.digest,
                    policy=code,
                    sha256=sha(net),
                    signals=policy.junctions.count("traffic_light"),
                    warnings=stats["warnings"],
                    turns=sum(policy.movement_mask),
                    signal_turns=len(phases),
                )
                dump(folder / "net.json", meta)
                folder.rename(dest)
        except Exception as e:
            failures.append((code, repr(e)))
    if failures:
        dump(root / "conversion_issues.json", failures)
    return row["parent"], row["edit"], failures


def report(rows):
    results = []
    for row in rows:
        for code in POLICIES:
            path = OUTPUT / row["parent"] / row["edit"] / code / "net.json"
            meta = json.loads(path.read_bytes()) if path.is_file() else dict(policy=code)
            results.append(
                dict(
                    **{k: row[k] for k in ("parent", "edit", "family", "role")},
                    ready=int(path.is_file()),
                    **meta,
                )
            )
    with (REPORT / "ann_v2_layout_networks.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        w.writeheader()
        w.writerows(results)
    print("compiled", sum(r["ready"] for r in results), "of", len(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    rows = layouts()
    if args.workers:
        cfg = json.loads((ROOT / "inbound_v2_01" / "design.json").read_bytes())
        require(sha(binary("netconvert")) == cfg["binaries"]["netconvert"], "different netconvert")
        # Interleave sizes, parents before edits, no ranking by outcome.
        order = sorted(rows, key=lambda r: (r["edit"] != "parent", r["edit"], r["seed"]))
        failed = 0
        with ProcessPoolExecutor(args.workers) as pool:
            for i, (parent, edit, issues) in enumerate(pool.map(build, order), 1):
                if issues and failed < 4:
                    print(parent, edit, issues[:1], flush=True)
                failed += len(issues)
                if i % 30 == 0:
                    print(i, "drawings,", failed, "unresolved controls", flush=True)
    report(rows)
    if args.workers and failed:
        raise SystemExit(1)
