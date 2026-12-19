"""First ANN development block. Run locally using the frozen reliability experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from atlus.data import file_hash, write_json
from .ann_split import partition
from .assess_geometry import read
from .geometry import REPORT, ROOT, catalog, table
from .repeat_inbound import BANKS, LOADS, execute

OUT = ROOT / "ann_block_01"


def selected():
    roles = read(REPORT / "ann_split_v1.csv")
    expected = partition(read(REPORT / "geometry_cohort.csv"))
    if roles != [{k: str(v) for k, v in r.items()} for r in expected]:
        raise ValueError("Assignment drift")
    block = [
        r for r in roles if r["role"] == "development" and 1 <= int(r["acquisition_order"]) <= 48
    ]
    if (
        len(block) != 51
        or len({r["group"] for r in block}) != 48
        or any(r["static_support"] != "True" or r["original_split"] != "development" for r in block)
    ):
        raise ValueError("Wrong development block")
    return block


def design():
    return dict(
        cities=sorted(x["city_id"] for x in selected()),
        banks=list(BANKS),
        loads=list(LOADS),
        split=file_hash(REPORT / "ann_split_v1.csv"),
        files={
            name: file_hash(Path(__file__).with_name(name))
            for name in ("geometry.py", "layer_a.py", "repeat_inbound.py", "acquire_ann.py")
        },
    )


def run(out, workers):
    plan = design()
    jobs = [(r, out) for r in catalog() if r["city_id"] in plan["cities"]]
    if len(jobs) != 51:
        raise ValueError("Catalog mismatch")
    jobs.sort(key=lambda pair: -int(pair[0]["edges"]))
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "design.json", plan)
    results = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(execute, job): job[0]["city_id"] for job in jobs}
        for future in as_completed(futures):
            city = futures[future]
            try:
                results.extend(future.result())
            except Exception as exc:
                write_json(out / (city + ".error.json"), dict(error=str(exc)))
    results.sort(key=lambda r: (r["city_id"], r["seed"], r["requested"], r["engine"]))
    table(out / "coverage.csv", results)
    count = sum(r["status"] == "complete" for r in results)
    print(count, "valid out of 1020")
    if count != 1020:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    run(args.output, args.workers)
