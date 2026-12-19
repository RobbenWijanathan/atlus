"""Refresh human-readable C1 evidence from the latest completed matched assessments."""

from pathlib import Path
import json
from collections import Counter
from statistics import mean

OUT = Path("dataset/outputs/c1/interventions")
REPORT = Path("dataset/reports/mobility_data_pilot/c1_intervention_results.md")
NAMES = dict(N="Numerical ANN", C="CNN", G="GNN", T="CatBoost")


def name(k):
    if k in ("no_change", "routing"):
        return {"no_change": "No change", "routing": "Routing alone"}[k]
    arm, kind = k.split("-")
    return NAMES[kind] + " (" + arm + ")"


def render():
    v = json.loads((OUT / "validation.json").read_bytes())
    counts = Counter(v["progress"].values())
    if v["matched"] != counts["complete"] or v["matched"] != len(v["details"]):
        raise ValueError("Inconsistent edit count")
    names = list(v["whole_mae"]["all"])
    names.sort(key=lambda n: v["whole_mae"]["all"][n][0])
    parts = [
        "# C1 whole-city and road modification validation",
        "",
        "[Design and coverage rules](c1_transfer_study.md) · [Source comparison](c1_transfer_results.md) · [Prediction details](../../outputs/c1/interventions/validation.json)",
        "",
        f"At this assessment {v['matched']} of {v['planned']} planned edits have both workloads and both repeats. "
        f"Maximum discrepancy on replay of the original validation predictions was {v['max_replay']:.7f} points.",
        "",
        "## Whole-city service and completion",
        "",
        "Each city contributes equally. Both endpoint workloads contribute equally within a city. The later footprint was absent from the original validation panel. Its city was already represented by crops. All three are development cases. The trip patterns differ by city, so a difference between cities cannot isolate a geometry effect.",
        "",
        "| Model and training source | Original two service MAE | Later service MAE | Three-city service MAE | Three-city completion MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in names:
        scores = v["whole_mae"]
        values = [scores[t][k][0] for t in ("frozen", "later", "all")] + [scores["all"][k][1]]
        parts.append(f"| {name(k)} | " + " | ".join(f"{x:.2f}" for x in values) + " |")
    parts += [
        "",
        "### Real-only numerical ANN by city",
        "",
        "The reference model here is the lowest real-road service MAE on the 119-drawing assessment. Two repeats provide a sensitivity check. Their range is not a confidence interval.",
        "",
        "| City | Pattern | Load | SUMO service | Repeat gap | Predicted service | Signed error | SUMO completion | Predicted completion |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, w in v["whole"].items():
        city = k.split("__")[0].title()
        for i, level in enumerate(("Low", "High")):
            s, c = w["truth"][i]
            a, b = w["predictions"]["real-N"][i]
            parts.append(
                f"| {city} | {w['pattern']} | {level} | {s:.2f} | {w['repeat_gap'][i][0]:.2f} | {a:.2f} | {a - s:+.2f} | {c:.2f} | {b:.2f} |"
            )
    for group, title in (("crop", "Crops"), ("full", "Whole footprints")):
        if group not in v["edits"]:
            continue
        summary = v["edits"][group]
        metrics = summary["metrics"]
        zero = metrics["no_change"]
        parts += [
            "",
            f"## {title} · prediction of changes",
            "",
            f"{zero['groups']} cities, {zero['rows'] // 2} completed edits, {zero['rows']} load cases. "
            f"The two repeat effects had opposite signs in {summary['opposite_repeat_signs']} cases. "
            f"The mean absolute difference between repeat effects was {summary['mean_repeat_gap']:.2f} points.",
            "",
            "Errors compare the predicted change with the simulated change. Positive gain means lower error than assuming zero change. The interval resamples whole cities. Direction counts require a two-point effect and consistent direction in both repeats. No qualifying cases means direction is unassessed.",
            "",
            "| Model | Service change MAE | Completion change MAE | Service gain [95% interval] | Closure MAE | Addition MAE | Direction correct |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k in sorted(metrics, key=lambda k: metrics[k]["service"]):
            m = metrics[k]
            lohi = m.get("interval95")
            gain = f"{m['gain'][0]:+.2f}"
            if lohi and group == "crop":
                gain += f" [{lohi[0][0]:+.2f}, {lohi[0][1]:+.2f}]"
            by_op = [
                f"{v['edits'][group + '_' + op]['metrics'][k]['service']:.2f}"
                if group + "_" + op in v["edits"]
                else "–"
                for op in ("close", "add")
            ]
            right = (
                f"{m['right']}/{m['qualifying']}" if m["qualifying"] and k != "no_change" else "–"
            )
            parts.append(
                f"| {name(k)} | {m['service']:.2f} | {m['completion']:.2f} | {gain} | {by_op[0]} | {by_op[1]} | {right} |"
            )
        parts += [
            "",
            "### Per-edit effects for the real-only numerical ANN",
            "",
            "| Drawing | Edit | Low SUMO | Low predicted | High SUMO | High predicted |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for case, details in sorted(v["details"].items()):
            drawing, op = case.rsplit("-", 1)
            if drawing.endswith("-full") != (group == "full"):
                continue
            effects = [mean(x[0] for x in y) for y in details["truth"]]
            pred = details["pred"]["real-N"]
            parts.append(
                f"| {drawing} | {op} | {effects[0]:+.2f} | {pred[0][0]:+.2f} | {effects[1]:+.2f} | {pred[1][0]:+.2f} |"
            )
    incomplete = [f"- {k} · {s}" for k, s in v["progress"].items() if s != "complete"]
    if incomplete:
        parts += ["", "## Recorded exclusions and holds", "", *incomplete]
    temp = REPORT.with_suffix(".tmp")
    temp.write_text("\n".join(parts) + "\n", encoding="utf8")
    temp.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    render()
