"""Rebuild the R3 development screen and matched traveler contrasts offline."""

import argparse
from collections import defaultdict
import io
import json
import zipfile

import numpy as np

from .ann_v2_bundle import POLICIES, dump, open_bundle
from .ann_v2_r3_colab import BASE, DATA, REPORT, digest, saved
from .ann_v2_r3_gpu import decision, grid
from .ann_v2_train import partition
from .evaluate_v2 import bootstrap, metrics


def read_prediction(path, task, test):
    with zipfile.ZipFile(path) as z, np.load(io.BytesIO(z.read(task + "/oof.npz"))) as f:
        if not np.array_equal(f["indices"], test):
            raise ValueError("Held-out indices changed")
        pred = f["pred"].astype(float)
    if (
        pred.shape != (len(test), 8, 4, 2)
        or not np.isfinite(pred).all()
        or pred.min() < 0
        or pred.max() > 1
    ):
        raise ValueError("Invalid predictions")
    return pred


def models():
    plan = json.loads((BASE / "transfer/plan.json").read_bytes())
    spec = plan["experiment"]
    ref = BASE.parent / "r2/reference.npz"
    design = REPORT / "ann_v2_r3_design.json"
    if (
        digest(design) != spec["design"]
        or digest(DATA / "manifest.json") != spec["manifest"]
        or digest(ref) != json.loads(design.read_bytes())["sha256"]["r1_reference"]
        or list(grid()) != plan["jobs"]
    ):
        raise ValueError("R3 comparison inputs changed")
    root = BASE / "returned"
    records = saved(root, plan)
    rows = open_bundle(DATA)
    groups = [r["group"] for r in rows]
    y = np.stack([np.load(DATA / r["city"] / "y.npz")["labels"] for r in rows])
    refs = {}
    losses = {}
    with np.load(ref) as z:
        for k in ("trees", "cnn", "road"):
            refs[k], losses[k] = metrics(y, z[k].astype(float).mean(0), groups)
    np.testing.assert_allclose(0.9 * refs["trees"]["high_rmse"], spec["threshold"], rtol=1e-10)
    results = {}
    eligible = []
    status = (
        json.loads((root / "complete.json").read_bytes())
        if (root / "complete.json").exists()
        else {}
    )
    if status and (
        status["experiment"] != spec
        or set(records) | set(status.get("skipped", {})) != set(plan["jobs"])
    ):
        raise ValueError("Inconsistent completion record")
    for kind in ("vision", "graph"):
        tasks = [t for t, (k, _, _) in grid().items() if k == kind and t in records]
        screen = decision(rows, records, kind, spec["threshold"])
        result = results[kind] = dict(fits=len(tasks), screen=screen, passed=None)
        if len(tasks) != 15:
            continue  # A partial arm is never ranked.
        predictions = np.full((3, len(rows), 8, 4, 2), np.nan)
        for task in tasks:
            _, fold, seed = grid()[task]
            _, test = partition(rows, fold)
            predictions[seed - 71, test] = read_prediction(root / (task + ".zip"), task, test)
        scores, loss = metrics(y, predictions.mean(0), groups)
        np.testing.assert_allclose(screen["bound"], scores["high_rmse"], atol=2e-5)
        comparisons = {k: bootstrap(v, loss) for k, v in losses.items()}
        passed = (
            scores["high_rmse"] <= spec["threshold"]
            and comparisons["trees"]["mse_gain"][0] > 0
            and scores["low_mae"] <= refs["trees"]["low_mae"] + 1
        )
        result.update(metrics=scores, paired_gain=comparisons, passed=bool(passed))
        if passed:
            eligible.append(
                (
                    scores["high_rmse"],
                    scores["inbound_mae"],
                    spec["parameters"][kind],
                    kind != "vision",
                    kind,
                )
            )
    return dict(
        experiment=spec,
        completed=len(records),
        references=refs,
        candidates=results,
        skipped=status.get("skipped", {}),
        finished=bool(status),
        selected=min(eligible)[-1] if status and eligible else None,
    )


def contrasts(records):
    """Keep both banks separate until all eight matched policy contrasts exist."""
    pairs = defaultdict(dict)
    for key, record in records.items():
        row = record["case"]
        if row["edit"] == "parent" or row["parent_case"] not in records:
            continue
        base = records[row["parent_case"]]
        if any(
            base["case"][k] != row[k]
            for k in ("population", "parent", "bank", "policy", "bank_sha256", "driver", "fold")
        ):
            raise ValueError("Unmatched cases " + key)
        index = (row["population"], row["parent"], row["edit"])
        cell = (int(row["bank"]), row["policy"])
        if cell in pairs[index]:
            raise ValueError("Repeated matched cell")
        pairs[index][cell] = record["points"] - base["points"]
    result = {"synthetic": [], "city": []}
    for (population, parent, edit), cells in sorted(pairs.items()):
        banks = [
            float(np.mean([cells[b, p] for p in POLICIES]))
            for b in (1, 2)
            if all((b, p) in cells for p in POLICIES)
        ]
        if len(banks) == 2:
            result[population].append(
                dict(
                    parent=parent, edit=edit, bank_delta=banks, change_points=float(np.mean(banks))
                )
            )
    return result


def pairs():
    from .ann_v2_r3_sumo import OUT, basename, jobs, verify

    rows = jobs()
    records = {}
    for row in rows:
        path = OUT / "done" / (basename(row) + ".zip")
        if path.exists():
            records[row["case"]] = verify(path, row)
    result = contrasts(records)
    finished = len(records) == len(rows)
    if finished and {k: len(v) for k, v in result.items()} != {"city": 40, "synthetic": 192}:
        raise ValueError("Missing paired contrasts")
    return dict(
        panel="matched, regenerated, 4000 inbound, two banks, diagnostic only",
        completed=len(records),
        total=len(rows),
        finished=finished,
        contrasts=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("models", "pairs"))
    panel = parser.parse_args().panel
    report = {"models": models, "pairs": pairs}[panel]()
    suffix = "" if report["finished"] else ".partial"
    dump(BASE / (panel + suffix + ".json"), report)
    print(panel, report["completed"], "finished", report["finished"])
