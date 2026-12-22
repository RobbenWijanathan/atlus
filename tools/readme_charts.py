"""Generate README charts from committed benchmark outputs and result tables.

Run from any directory with Python and Matplotlib installed. No training, source
archives or simulator are needed. The chart inputs are archived development
aggregates, not an independent reproduction of the original model predictions.
"""

import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reproduce import table


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
INK = "#19334b"
TEAL = "#087e8b"
BLUE = "#52708e"
GRAY = "#abb7c4"


def inputs():
    """Cross-check the app's two-load averages against the C1 publication."""
    raw = (ROOT / "atlus-web/benchmark.js").read_text(encoding="utf-8").strip()
    prefix = "const benchmark="
    if not raw.startswith(prefix) or not raw.endswith(";"):
        raise ValueError("Unexpected benchmark format")
    benchmark = json.loads(raw[len(prefix):-1])
    text = (ROOT / "results/tables.md").read_text(encoding="utf-8")
    transfer = table(text, "source transfer")
    whole = {r[0]: list(map(float, r[1:])) for r in table(text, "whole footprints")}
    models = [("Numerical ANN", "N"), ("Directed GNN", "G"),
              ("CNN", "C"), ("CatBoost", "T"), ("Routing only", None)]
    development = []
    counts = set()
    for label, kind in models:
        key = "routing" if kind is None else "real-" + kind
        error = mean(float(benchmark[level]["mae"][key]) for level in ("0", "4"))
        if not math.isfinite(error) or error < 0:
            raise ValueError("Invalid development MAE")
        if kind:
            name = "GNN" if kind == "G" else label
            row = next(r for r in transfer if r[0] == name and r[1] == "real")
            if not math.isclose(error, float(row[3]), abs_tol=.010001):
                raise ValueError(f"App and publication disagree for {label}")
            counts.update(len(benchmark[level]["errors"][key]) for level in ("0", "4"))
        development.append((label, error))
    if len(counts) != 1:
        raise ValueError("Different map counts across models or loads")
    ann = whole["Numerical ANN (mixed)"]
    routing = whole["Routing alone"]
    for low, high, overall, _ in (ann, routing):
        if not math.isclose(mean((low, high)), overall, abs_tol=.010001):
            raise ValueError("Inconsistent whole-city mean")
    return development, counts.pop(), ann, routing


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False,
        "axes.axisbelow": True, "grid.color": "#e2e8ee",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "svg.hashsalt": "atlus-readme",
    })


def save(fig, name, description):
    fig.savefig(ASSETS / f"{name}.png", dpi=180,
                metadata={"Title": name, "Description": description})
    fig.savefig(ASSETS / f"{name}.svg", metadata={"Date": None,
                "Title": name, "Description": description})
    plt.close(fig)


def development_chart(rows, maps):
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    fig.subplots_adjust(left=.20, right=.94, top=.76, bottom=.25)
    fig.text(.04, .92, f"{rows[0][1]:.2f}-point error against simulated service", fontsize=21, weight="bold")
    fig.text(.04, .85, "C1 real-layout development | mean over light and heavy demand", fontsize=12)
    values = [value for _, value in rows]
    bars = ax.barh(range(len(rows)), values, height=.58,
                   color=[TEAL, BLUE, BLUE, BLUE, GRAY])
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, math.ceil(max(values)) + .7)
    ax.set_xlabel("Service mean absolute error (points, lower is better)", labelpad=12)
    ax.set_ylabel("Predictor", labelpad=12)
    ax.set_xticks(range(math.ceil(max(values)) + 1))
    ax.grid(axis="x")
    ax.tick_params(axis="both", length=0, pad=8)
    for bar, value in zip(bars, values):
        ax.text(value + .08, bar.get_y() + bar.get_height()/2,
                f"{value:.2f}", va="center", fontsize=13, weight="bold")
    description = (f"{maps} real validation maps; targets average two SUMO repeats. "
                   "City groups weighted equally. All learned models trained on real layouts.")
    fig.text(.04, .10, description, fontsize=9)
    fig.text(.04, .055, "Validation informed model selection. Source: atlus-web/benchmark.js", fontsize=9)
    save(fig, "development-error", description)


def whole_city_chart(ann, routing):
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    fig.subplots_adjust(left=.11, right=.96, top=.72, bottom=.26)
    fig.text(.04, .92, "Whole-city prediction is harder under heavy demand", fontsize=20, weight="bold")
    fig.text(.04, .85, "Four whole-city footprints | numerical ANN trained on real and synthetic layouts", fontsize=11)
    for offset, values, label, color in (
        (-.18, routing[:2], "Routing only", GRAY),
        (.18, ann[:2], "Numerical ANN (mixed training)", TEAL),
    ):
        bars = ax.bar([i+offset for i in range(2)], values, width=.32, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value+.55,
                    f"{value:.2f}", ha="center", fontsize=12, weight="bold")
    ax.set_xticks([0, 1], ["Light demand", "Heavy demand"])
    ax.set_xlabel("Travel workload", labelpad=10)
    ax.set_ylabel("Service mean absolute error (points)", labelpad=10)
    ax.set_ylim(0, math.ceil(max(routing[:2])/5)*5 + 5)
    ax.grid(axis="y")
    ax.tick_params(axis="both", length=0, pad=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=10)
    description = (f"The mixed-training ANN averages {ann[2]:.2f} points MAE over the two workloads. "
                   "Lower error is better.")
    fig.text(.04, .10, description, fontsize=10)
    fig.text(.04, .055, "Source: results/tables.md, C1 whole footprints. These aggregates have no displayed uncertainty intervals.", fontsize=9)
    save(fig, "whole-city-error", description)


def main():
    development, maps, ann, routing = inputs()
    ASSETS.mkdir(exist_ok=True)
    style()
    development_chart(development, maps)
    whole_city_chart(ann, routing)
    for label, value in development:
        print(f"{label}: {value:.2f} points MAE")
    print(f"Whole-city ANN: light {ann[0]:.2f}, heavy {ann[1]:.2f}, mean {ann[2]:.2f}")
    print("Wrote two PNG charts and two SVG exports to assets/")


if __name__ == "__main__":
    main()
