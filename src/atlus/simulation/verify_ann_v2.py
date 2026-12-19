"""Cross-check published evidence, ANN inputs and training targets without fitting."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .ann_v2_bundle import LOADS, POLICIES, PROTOCOL, check_assignment, features, open_bundle, sha
from .ann_v2_data import GraphBatch, validate
from .campaign_v2 import BASE, name
from .plan_inbound_v2 import design, read, SPLIT
from .snapshot_v2 import require


def check_inputs(path, rows, cells):
    banks = Counter()
    for row in rows:
        city = row["city"]
        folder = path / city
        with np.load(folder / "y.npz") as f:
            y = f["labels"]
        for j, x in enumerate(features(folder)):
            off = [len(x[k]) for k in ("xy", "road", "turn", "route")]
            conversion = BASE / city / ("network-" + POLICIES[j]) / "conversion.json"
            metadata = json.loads(conversion.read_bytes())
            require(
                (metadata["graph"], metadata["code"]) == (row["graph"], POLICIES[j]),
                "map or policy mismatch",
            )
            validate(GraphBatch(**x, offsets=np.array([[0] * 4, off])))
            require(
                off[-1] == 4096
                and x["context"][0, 0] == 1
                and np.all(x["route"][:, -1] == 4000 / 4096),
                "probe budget " + city,
            )
            for k, ptr in [("road", "paths"), ("turn", "turns")]:
                counts = np.bincount(x[ptr], minlength=len(x[k]))
                require(np.allclose(x[k][:, -1], counts * 4000 / 4096), "probe flow " + city)
            require(np.isclose(1 - x["route"][:, 2].mean(), x["context"][0, 6]), "reachability")
            banks["graphs"] += 1
            banks["probes"] += off[-1]
            banks["unreachable"] += int(x["route"][:, 2].sum())
        targets = np.full_like(y, np.nan)
        for c in cells[city]:
            require(
                (row["group"], row["fold"], row["order"], row["panel"])
                == (c["group"], c["fold"], c["acquisition_order"], c["panel"]),
                "split " + city,
            )
            if c["policy"] == "LFA":
                continue
            key = (
                POLICIES.index(c["policy"]),
                LOADS.index(c["load"]),
                c["bank"] - 1,
                c["engine"] - 1,
            )
            targets[key] = c["points"] / 100, (c["running"] + c["waiting"]) * 10 >= c["load"]
            banks["labels"] += 1
        np.testing.assert_array_equal(y, targets, err_msg=city)
    return dict(banks)


def describe(cells):
    # Only whole parent groups. Unit of aggregation is the group, not the job.
    maps = defaultdict(list)
    for city, runs in cells.items():
        maps[runs[0]["group"]].append(city)
    values = {}
    for city, runs in cells.items():

        def vector(r):
            return np.array(
                [
                    r["points"],
                    r["backlog"] >= 0.10,
                    r["standstill"],
                    r["no_path"] / r["load"],
                    r["backlog"],
                    r["waiting"] / r["load"],
                ],
                float,
            )

        first = {(r["policy"], r["load"], r["bank"]): vector(r) for r in runs if r["engine"] == 1}
        curves = np.array(
            [
                [
                    np.mean([first[p, q, b] for b in ((1, 2) if q == 4000 else (1,))], 0)
                    for q in LOADS
                ]
                for p in POLICIES
            ]
        )
        banks = np.array([[first[p, 4000, b][0] for p in POLICIES] for b in (1, 2)])
        # Primary policy comparisons use the first engine. The variance
        # diagnostic separately averages engine repeats inside their bank.
        repeated = np.array(
            [
                [
                    np.mean(
                        [
                            r["points"]
                            for r in runs
                            if (r["policy"], r["load"], r["bank"]) == (p, 4000, b)
                        ]
                    )
                    for p in POLICIES
                ]
                for b in (1, 2)
            ]
        )
        centered = repeated - repeated.mean(1, keepdims=True)
        score = curves[:, -1, 0]
        signs = np.array(
            [[1 if p[i] == choice else -1 for i, choice in enumerate("SHR")] for p in POLICIES]
        )
        high = [
            r for r in runs if r["policy"] in POLICIES and r["load"] == 4000 and r["engine"] == 1
        ]
        arms = np.array([[first[p, 4000, b] for p in POLICIES] for b in (1, 2)])
        treatment = np.array([arms[:, signs[:, 0] == s].mean(1) for s in (-1, 1)])
        values[city] = dict(
            curve=curves.mean(0),
            policy_range=float(np.ptp(score)),
            signal_pair=treatment,
            high_contrasts=score @ signs / 4,
            policy_variance=float(centered[0] @ centered[1] / len(POLICIES)),
            mean_noise_variance=float((banks[0].mean() - banks[1].mean()) ** 2 / 4),
            exposed=float(np.mean([r["exposed"] / 4000 for r in high])),
            bank_gap=float(abs(np.diff(banks.mean(1))[0])),
            conditional_gap=float(np.abs(banks[0] - banks[1]).mean()),
            rebound=float(np.mean(np.diff(curves[:, :, 0], axis=1) > 0)),
        )

    def grouped(key):
        return np.array([np.mean([values[c][key] for c in cities], 0) for cities in maps.values()])

    pair = grouped("signal_pair")  # group, control, bank, metric
    return dict(
        maps=len(cells),
        groups=len(maps),
        curve=grouped("curve").mean(0).tolist(),
        signal_pair=pair.mean((0, 2)).tolist(),
        signals_lower_both=int((pair[:, 1, :, 0] < pair[:, 0, :, 0]).all(1).sum()),
        high_contrasts=grouped("high_contrasts").mean(0).tolist(),
        negative_policy_variances=sum(r["policy_variance"] < 0 for r in values.values()),
        **{
            k: grouped(k).mean().item()
            for k in (
                "bank_gap",
                "conditional_gap",
                "policy_range",
                "rebound",
                "policy_variance",
                "mean_noise_variance",
                "exposed",
            )
        },
    )


def verify(snapshot, data, out):
    info = json.loads(snapshot.read_bytes())
    require(
        info["protocol"] == PROTOCOL
        and not info["errors"]
        and info["published"] == len(info["records"]),
        "unresolved evidence",
    )
    jobs = list(design(read(SPLIT)))
    expected = Counter(c["city_id"] for c in jobs)
    split = {
        r["city_id"]: dict(
            city=r["city_id"],
            group=r["group"],
            fold=r["fold"],
            order=r["acquisition_order"],
            panel=r["panel"],
        )
        for r in jobs
    }
    check_assignment(split.values())
    cells = defaultdict(list)
    seen = set()
    for r in info["records"]:
        key = name(r)
        require(
            key not in seen and sha(BASE / key / "verified.json") == r["digest"],
            "changed cell " + key,
        )
        seen.add(key)
        cells[r["city_id"]].append(r)
    done = set(info["complete"])
    require(all(len(cells[k]) == expected[k] for k in done), "incomplete")
    incomplete = {r["group"] for r in split.values() if r["city"] not in done}
    whole = {k: cells[k] for k in sorted(done) if split[k]["group"] not in incomplete}
    rows = open_bundle(data, smoke=True)
    rows = [r for r in rows if r["city"] in done]
    require({r["city"] for r in rows} == done, "snapshot maps missing from bundle")
    report = dict(
        snapshot=sha(snapshot),
        manifest=sha(data / "manifest.json"),
        planned=len(jobs),
        checked=len(seen),
        complete=len(done),
        started=len(cells),
        max_error=max(r["error"] for r in info["records"]),
        inherited=sum(r["inherited"] for r in info["records"]),
        requests=sum(r["load"] for r in info["records"]),
        training=check_inputs(data, rows, cells),
        diagnostics=describe(whole),
    )
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["city", "group", "fold", "planned", "checked", "complete", "in_diagnostics"]
        )
        for city, r in sorted(split.items()):
            writer.writerow(
                [
                    city,
                    r["group"],
                    r["fold"],
                    expected[city],
                    len(cells[city]),
                    int(city in done),
                    int(city in whole),
                ]
            )
    out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify(args.snapshot, args.data, args.out)
