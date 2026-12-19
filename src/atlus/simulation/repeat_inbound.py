"""Repeat the inbound benchmark with trip draws separate from the SUMO streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from atlus.data import file_hash, write_json
from .assess_geometry import read
from .geometry import ROOT, REPORT, catalog, graph, table
from .layer_a import convert, simulate, bank

BANKS = tuple(range(8101, 8106))
LOADS = (1000, 4000)
OUT = ROOT / "reliability"


def engines(seed):
    start = 9101 + 2 * BANKS.index(seed)
    return start, start + 1


def cell_name(b, d, n):
    return f"b{b}_d{d}_n{n}"


def run_cell(root, row, net, conversion, arrays, b, d, n):
    path = root / cell_name(b, d, n)
    path.mkdir()
    result = simulate(
        path,
        row["city_id"],
        net,
        *conversion,
        "inbound",
        n,
        b,
        arrays,
        simulation_seed=d,
        trace=True,
    )
    result.update(engine=d, proposals=len(arrays[3]), route_hash=file_hash(path / "routes.xml"))
    write_json(path / "result.json", result)
    return result


def execute(job):
    row, out = job
    root = out / row["city_id"]
    root.mkdir()
    _, net = graph(row)
    conversion = convert(net, root)
    write_json(
        root / "sources.json",
        dict(graph=row["graph_sha256"], network=file_hash(root / "base.net.xml")),
    )
    records = []
    for b in BANKS:
        try:
            arrays = bank(net, row["city_id"], "inbound", b, max(LOADS))
        except ValueError as exc:
            write_json(root / f"b{b}.error.json", dict(error=str(exc)))
            continue
        for n in LOADS:
            for d in engines(b):
                try:
                    record = run_cell(root, row, net, conversion, arrays, b, d, n)
                except Exception as exc:
                    write_json(root / (cell_name(b, d, n) + ".error.json"), dict(error=str(exc)))
                    continue
                records.append(record)
                table(root / "coverage.csv", records)
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    cohort = [r for r in read(REPORT / "geometry_cohort.csv") if r["pilot"] == "True"]
    if len(cohort) != 24 or any(r["split"] != "development" for r in cohort):
        raise ValueError("Frozen development set required")
    ids = {r["city_id"] for r in cohort}
    # Schedule slower jobs first. This affects execution order only.
    timings = {
        r["city_id"]: float(r["seconds"])
        for r in read(REPORT / "geometry_inbound.csv")
        if r["requested"] == "4000"
    }
    jobs = [(r, args.output) for r in catalog() if r["city_id"] in ids]
    jobs.sort(key=lambda item: -timings[item[0]["city_id"]])
    args.output.mkdir(exist_ok=False, parents=True)
    write_json(
        args.output / "design.json",
        dict(
            cities=sorted(ids),
            banks=BANKS,
            loads=LOADS,
            protocol=file_hash(REPORT / "reliability_protocol.md"),
            files={
                f: file_hash(Path(__file__).with_name(f))
                for f in ("geometry.py", "layer_a.py", "repeat_inbound.py")
            },
        ),
    )
    with ProcessPoolExecutor(args.workers) as pool:
        results = [r for rows in pool.map(execute, jobs) for r in rows]
    table(args.output / "coverage.csv", results)
    print(len(results), "runs", sum(r["status"] == "complete" for r in results), "valid")
    if len(results) != 480 or any(r["status"] != "complete" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
