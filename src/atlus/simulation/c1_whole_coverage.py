"""Separate rolling validation of every eligible real footprint, without reselecting models."""

import time
import numpy as np
from .c1_validation import OUT, models, panel, paths, read, record, save, lock_id
from .c1_graphs import ROOT, Path
from .c1_interventions import sim
from .c1_compare import summarize
from .c1_validation_report import name

DEST = Path("dataset/reports/mobility_data_pilot/c1_whole_coverage.md")


def coverage():
    cohort = read(OUT / "cohort.json")
    original = {r["id"] for r in cohort["rows"]}
    lock = lock_id()
    if lock != cohort["lock"]:
        raise ValueError("Trial policy drift")
    idx = {r["id"]: i for i, r in enumerate(panel()) if r["split"] == "validation"}
    eligible = []
    inventory = {}
    for r in read(ROOT / "plan.json"):
        if r["split"] != "validation" or r["kind"] != "full":
            continue
        k = r["id"]
        meta = read(paths(r)[0])
        if meta["row"] != r:
            raise ValueError("Wrong graph metadata")
        folder = sim.RUNS / k
        steps = sum((folder / f"{i}.json").exists() for i in range(4))
        if not meta["ok"]:
            reason = "Graph held · " + meta["error"]
        elif (folder / "error.json").exists():
            reason = "Trial held · " + read(folder / "error.json")["error"].split("(")[0]
        elif steps != 4:
            reason = f"{steps}/4 endpoint trials"
        else:
            reason = (
                "Frozen" if k in idx else ("First extension" if k in original else "Additional")
            )
            eligible.append(r)
        inventory[k] = reason
    return inventory, eligible, idx, lock


def analyze():
    inventory, eligible, idx, lock = coverage()
    models_by_key = models()
    scored = {}
    for r in eligible:
        scored[r["id"]] = record(r, None, models_by_key, idx, lock)
    text = [
        "# Rolling whole-footprint coverage",
        "",
        "All real whole footprints assigned to C1 validation. Each requires four verified endpoint trials. The frozen comparison and first extension retain their original membership. Additional footprints are reported separately here. Calibration and test labels stay sealed. This coverage is specific to the C1 development plan, not the entire city catalog.",
        "",
        "| City | Availability | Low service | High service | High repeat gap | Real numerical ANN high prediction |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, status in inventory.items():
        city = k.split("__")[0].replace("_", " ").title()
        values = "– | – | – | –"
        if k in scored:
            score = scored[k]
            a = np.array(score["truth"])[:, :, 0]
            values = f"{a[0].mean():.2f} | {a[1].mean():.2f} | {abs(a[1, 1] - a[1, 0]):.2f} | {score['pred']['real-N'][1][0]:.2f}"
        text.append(f"| {city} | {status} | {values} |")
    text += [
        "",
        f"## {len(scored)} of {len(inventory)} eligible for comparison",
        "",
        "Mean absolute errors in points. Equal city and workload weights. Model order follows overall service MAE on the eligible footprints. The small sample and different travel patterns prevent an independent accuracy claim.",
        "",
        "| Model | Low service | High service | Overall service | Overall completion |",
        "|---|---:|---:|---:|---:|",
    ]
    errors = {
        key: np.asarray(
            [abs(np.subtract(s["pred"][key], np.mean(s["truth"], axis=1))) for s in scored.values()]
        )
        for key in next(iter(scored.values()))["pred"]
    }
    for k, a in sorted(errors.items(), key=lambda item: item[1][:, :, 0].mean()):
        text.append(
            f"| {name(k)} | {a[:, 0, 0].mean():.2f} | {a[:, 1, 0].mean():.2f} | {a[:, :, 0].mean():.2f} | {a[:, :, 1].mean():.2f} |"
        )
    details = read(OUT / "validation.json")["details"]
    paired = {}
    for domain in ("crop", "full"):
        cases = [
            (k.rsplit("-", 1)[0], item)
            for k, item in details.items()
            if k.rsplit("-", 1)[0].endswith("-full") == (domain == "full")
        ]
        if not cases:
            continue
        groups = [(2 * i + j, g) for i, (g, _) in enumerate(cases) for j in range(2)]
        actual = np.vstack([np.mean(item["truth"], axis=1) for _, item in cases])
        values = {
            key: abs(np.vstack([item["pred"][key] for _, item in cases]) - actual) for key in errors
        }
        paired[domain] = {key: summarize(groups, x, values["routing"]) for key, x in values.items()}
        z = paired[domain]["real-N"]
        line = f"Real-only numerical ANN service MAE improvement over static routing on {len(cases)} edits was {z['gain'][0]:+.2f} points."
        if domain == "crop" and "interval95" in z:
            lo, hi = z["interval95"][0]
            line += f" The exploratory 95% paired city interval was [{lo:+.2f}, {hi:+.2f}]."
        text += ["", f"## Edit sensitivity on {domain} drawings", "", line]
    save(
        OUT / "whole_coverage.json",
        dict(created=time.time(), inventory=inventory, scored=scored, paired=paired),
    )
    DEST.write_text("\n".join(text) + "\n", encoding="utf8")
    print(DEST, flush=True)


if __name__ == "__main__":
    analyze()
