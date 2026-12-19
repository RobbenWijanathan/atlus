"""Summarize the completed clean source comparison from verified out-of-training predictions."""

import json
from pathlib import Path
import hashlib
import numpy as np
from collections import defaultdict

ROOT = Path("dataset/outputs/c1/ann/restored")
REPORT = Path("dataset/reports/mobility_data_pilot/c1_transfer_results.md")
FAMILIES = dict(N="Numerical ANN", C="CNN", G="GNN", T="CatBoost")
ARMS = ("real", "synthetic", "mixed")
FILE = ROOT / "fit-200/study-group-71-GCNT-real-synthetic-mixed.json"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    joint = read(FILE)
    metrics = joint["results"]
    vals = {}
    for k in FAMILIES:
        for arm in ARMS:
            name = arm + "-" + k
            folder = FILE.parent / "study" / "group" / arm / (k + "-71")
            task = read(folder / "task.json")
            result = read(folder / "result.json")
            path = Path(task["evaluation"]) / "panel.json"
            if (
                task["arm"] != arm
                or task["kind"] != k
                or task["seed"] != 71
                or task["evaluation_sha"] != joint["panel"]
                or sha(path) != joint["panel"]
                or sha(folder / "assessment.npz") != result["bank"]
                or metrics[name] != result["metrics"]
                or sha(folder / "task.json") != result["task"]
            ):
                raise ValueError("Unmatched release")
            doc = read(path)
            if doc["track"] != "study" or doc["milestone"] != 200:
                raise ValueError("Wrong study")
            rows = doc["records"]
            local = read(Path(task["panel"]) / "panel.json")
            if k != "T":
                parent = read(
                    ROOT / "fit-100" / "study" / "group" / arm / (k + "-71") / "result.json"
                )
                if parent["model"]["sha"] != result["model"]["lineage"]["parent"]:
                    raise ValueError("Wrong starting model")
            if any(
                arm != "mixed" and (r["kind"] == "synthetic") != (arm == "synthetic")
                for r in local["records"]
            ):
                raise ValueError("Source leakage")
            with np.load(folder / "assessment.npz") as z:
                p = z["values"]
            indices = [
                (i, l)
                for i, r in enumerate(rows)
                if r["split"] == "validation"
                for l, *_ in r["targets"]
            ]
            np.testing.assert_array_equal(p[:, :2], indices)
            groups = defaultdict(list)
            for i, l, s, c, ps, pc in p:
                r = rows[int(i)]
                if r["kind"] != "synthetic" and l in (0, 4):
                    groups[r["group"]].append([ps - s, pc - c, c, pc])
            v = np.array([np.mean(groups[g], 0) for g in sorted(groups)])
            if len(v) != 12:
                raise ValueError("Wrong real group count")
            vals[name] = dict(
                mean=v.mean(0),
                over=int((v[:, 1] > 0).sum()),
                epoch=result["model"].get("epoch"),
                chosen=result["model"].get("selected"),
            )
    return joint, vals


def render():
    report, details = collect()
    text = [
        "# Frozen C1 transfer results",
        "",
        "Seed 71 · Development validation · [Study rules](c1_transfer_study.md) · [Paired estimates](../../outputs/c1/ann/restored/fit-200/study-group-71-GCNT-real-synthetic-mixed.json)",
        "",
        "Service MAE in score points. Each validation city or synthetic base has one vote. The 50/50 column gives each source half the weight. Whole covers the original two complete validation footprints. The last column gives completion MAE on real roads.",
        "",
        "| Model | Training | Selected / epochs | Real | Synthetic | Mixed | 50/50 | High real | Whole | Completion |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, desc in FAMILIES.items():
        for arm in ARMS:
            n = arm + "-" + k
            m = report["results"][n]
            v = details[n]
            training = f"{v['chosen']} / {v['epoch']}" if k != "T" else "200 trees"
            scores = [
                m[tag]["service"]
                for tag in ("real", "synthetic", "mixed", "balanced_mixed", "real_level4", "full")
            ]
            scores.append(m["real"]["completion"])
            text.append(
                f"| {desc} | {arm} | {training} | " + " | ".join(f"{s:.2f}" for s in scores) + " |"
            )
    text += [
        "",
        "## Effect of adding complementary data",
        "",
        "Positive means the mixed model lowered error. Intervals are 95% paired group bootstrap estimates conditional on the fitted models, without multiplicity correction. They exclude training-seed variability. Different sample sizes and selection populations prevent a fixed-budget interpretation.",
        "",
        "| Model | Evaluation source | Service improvement [95% interval] | Completion improvement [95% interval] |",
        "|---|---|---:|---:|",
    ]
    for k, desc in FAMILIES.items():
        for arm in ("real", "synthetic"):
            v = report["paired"][f"{arm}-{k}_to_mixed-{k}_on_{arm}"]
            fields = [
                f"{gain:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                for gain, (lo, hi) in zip(v["gain"], v["interval95"], strict=True)
            ]
            text.append(f"| {desc} | {arm} | " + " | ".join(fields) + " |")
    text += [
        "",
        "## Completion calibration on real roads",
        "",
        "Each entry averages endpoint workloads within cities, then across 12 cities. Bias is predicted minus simulated completion. The last column counts cities with positive mean bias.",
        "",
        "| Model | Training | Simulated | Predicted | Bias | Overestimated |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, desc in FAMILIES.items():
        for arm in ARMS:
            v = details[arm + "-" + k]
            _, bias, c, pc = v["mean"]
            text.append(f"| {desc} | {arm} | {c:.2f} | {pc:.2f} | {bias:+.2f} | {v['over']}/12 |")
    REPORT.write_text("\n".join(text) + "\n", encoding="utf8")
    print(REPORT)


if __name__ == "__main__":
    render()
