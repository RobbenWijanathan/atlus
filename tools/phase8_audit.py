"""Read-only integrity check for the completed development campaign. Run from repo root."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


OUT = Path("dataset/outputs/r4p8")
REPORT = Path("dataset/reports/mobility_data_pilot")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_traces():
    lock = OUT / "lock.json"
    source = read(lock)
    verified = read(OUT / "verified.json")
    require(source["protocol"] == digest(REPORT / "r4_phase8_protocol.md"), "Changed protocol")
    require(source["code"] == digest(Path("src/atlus/simulation/p7_traces.py")), "Changed recorder")
    require(verified["lock"] == digest(lock) and not verified["errors"], "Unverified traces")
    records = verified["good"]
    require(len(source["jobs"]) == len(records) == 228, "Incomplete coverage")
    jobs = source["jobs"]
    require({j["digest"] for j in jobs} == set(records), "Different trace IDs")
    require(len({j["city"] for j in jobs}) == 32 and
            len({(j["key"], j["seed"]) for j in jobs}) == 228 and
            set(Counter(j["key"] for j in jobs).values()) == {4}, "Grouping")
    counts = []
    for j in jobs:
        rec = records[j["digest"]]
        path = OUT / "traces" / (j["digest"] + ".npz")
        require(rec["job"] == j and digest(path) == rec["sha"], path)
        with np.load(path) as z:
            require(z["road"].shape == (71, j["roads"]) and z["counts"].shape == (71, 6), path)
            counts.append(z["counts"])
    h = np.array([j["H"] for j in jobs], dtype=bool)
    rates = read(OUT / "analysis.json")
    require(h.sum() == rates["positive"] == 42 and rates["n"] == len(h), "Event counts")
    for t in (1800, 3000, 3600):
        pred = np.stack(counts)[:, t // 60, 4] > 0
        reported = rates["results"][f"{t}loop25"]
        require((pred & h).sum() == reported["tp"] and
                (pred & ~h).sum() == reported["fp"], t)
    print(f"Verified {len(h)} traces, {len(h) * 71} snapshots and {h.sum()} standstills")


def check_models():
    lock = OUT / "road/lock.json"
    for name, expected in read(lock).items():
        require(digest(Path(name)) == expected, name)
    complete = Counter()
    for fold in (1, 2, 3):
        for seed in (71, 173, 317):
            initial = set()
            for arm in ("J0", "J"):
                name = f"{arm}-{fold}-{seed}"
                folder = lock.parent / name
                h = read(folder / "history.json")
                require(h["signature"][:2] == [digest(lock), name] and h["done"], name)
                require(h["predictions"] == digest(folder / "out.npz"), name)
                require(any(digest(p) == p.stem.split("-")[-1]
                            for p in folder.glob(f"{h['step']:08d}-*.pt")), name)
                initial.add(h["init"])
                complete[h["done"]] += 1
            require(len(initial) == 1, "Paired initialization")
    print("Verified local GPU predictions and final checkpoints", dict(complete))


def development_inventory():
    def index(name):
        with (REPORT / f"r4_{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        unique = {i["city"]: i for i in rows}
        require(len(unique) == len(rows), name)
        return unique

    sources, extracts, previous = map(index, ("sources", "extracts", "phase5_cities"))
    groups = {i["group"] for i in previous.values()}
    candidates = {k: i["r4_group"] for k, i in sources.items() if
                  i["role"] == "development" and i["quarantine_group"] == "0" and
                  k not in previous and i["r4_group"] not in groups}
    available = sorted(set(candidates) & set(extracts))
    for k in available:
        require(digest(Path(extracts[k]["path"])) == extracts[k]["sha256"], k)
    print(f"Catalog {len(sources)}, extract ledger {len(extracts)}, previous roster {len(previous)}")
    print(f"New development candidates {len(candidates)} across {len(set(candidates.values()))} groups")
    print("With matching extract hash, eligibility untested", available)


if __name__ == "__main__":
    check_traces()
    check_models()
    development_inventory()
