"""OOF metrics, paired ablations, descriptive plots, and result-based interpretations."""

import json
import numpy as np
import pandas as pd

from .commute_models import COMPARISONS, TARGETS
from .data import fingerprint, write_json
from .graph_experiment import lock_json, metrics, seal, verify_seal


def mae_skill(model_mae, baseline_mae):
    return 1 - model_mae / baseline_mae if baseline_mae > 0 else None


def target_metrics(actual, predicted):
    scores = metrics(actual, predicted)
    if len(actual) < 2 or np.ptp(np.asarray(actual)) == 0:
        scores["r2"] = None
    return scores


def make_reports(experiment, predictions):
    from .commute_experiment import check_task

    rows, run = experiment["cohort"], experiment["run"]
    keys = ["target", "feature_set", "model"]
    expected = {(target, feature_set, name) for target in TARGETS for feature_set, name in COMPARISONS}
    if (set(map(tuple, predictions[keys].drop_duplicates().to_numpy())) != expected
            or predictions.duplicated([*keys, "city_id"]).any()
            or len(predictions) != len(rows) * len(expected)):
        raise ValueError("Models/targets do not share the complete OOF cohort")
    records = []
    for (target, feature_set, name, fold), table in predictions.groupby([*keys, "fold"], sort=True):
        ids = experiment["folds"].loc[experiment["folds"].fold.eq(fold), "city_id"]
        valid = rows.set_index("city_id").loc[ids].reset_index()
        check_task(table, valid, target, feature_set, name, fold)
        records.append(dict(target=target, feature_set=feature_set, model=name, fold=int(fold),
            units=TARGETS[target]["units"], cities=len(table), **target_metrics(table.actual, table.predicted)))
    scores = pd.DataFrame(records)
    for index, score in scores.iterrows():
        baseline = scores.loc[scores.target.eq(score.target) & scores.fold.eq(score.fold) & scores.model.eq("median"), "mae"].iloc[0]
        scores.loc[index, "mae_skill"] = mae_skill(score.mae, baseline)
        scores.loc[index, "mae_skill_reason"] = "" if baseline > 0 else "Median baseline MAE is zero; skill undefined"
    report = run / "reports"
    report.mkdir(exist_ok=True)
    lock_json(report / "inputs.json", dict(predictions=fingerprint(predictions.to_dict("records"))))
    if verify_seal(report):
        return pd.read_csv(report / "model_comparison.csv")
    summary = []
    for (target, feature_set, name), table in predictions.groupby(keys, sort=True):
        folds = scores[scores.target.eq(target) & scores.feature_set.eq(feature_set) & scores.model.eq(name)]
        record = dict(target=target, feature_set=feature_set, model=name, units=TARGETS[target]["units"],
                      cities=len(table), groups=int(rows.split_group.nunique()))
        for metric in ("mae", "rmse", "r2", "mae_skill"):
            record.update({f"{metric}_mean": folds[metric].mean(), f"{metric}_std": folds[metric].std(),
                           f"{metric}_defined_folds": int(folds[metric].notna().sum())})
        record.update({f"pooled_oof_{key}": value for key, value in target_metrics(table.actual, table.predicted).items()})
        baseline = predictions[predictions.target.eq(target) & predictions.model.eq("median")]
        record["pooled_oof_mae_skill"] = mae_skill(record["pooled_oof_mae"], metrics(baseline.actual, baseline.predicted)["mae"])
        summary.append(record)
    summary = pd.DataFrame(summary)
    predictions.to_csv(report / "oof_predictions.csv", index=False)
    scores.to_csv(report / "fold_metrics.csv", index=False)
    summary.to_csv(report / "model_comparison.csv", index=False)
    write_json(report / "metrics.json", dict(summary=json.loads(summary.to_json(orient="records")),
        folds=json.loads(scores.to_json(orient="records")), residual="actual - predicted",
        undefined="Zero baseline MAE makes skill undefined; insufficient/constant validation targets may make R2 undefined",
        evaluation="Internal group CV; fold SD is descriptive, not an independent-sample significance test"))
    paired = []
    for target in TARGETS:
        for name in ("ridge", "extra_trees"):
            table = scores[scores.target.eq(target) & scores.model.eq(name)]
            wide = table.pivot(index="fold", columns="feature_set", values=["mae", "r2", "mae_skill"])
            for fold in wide.index:
                paired.append(dict(target=target, model=name, fold=int(fold), units=TARGETS[target]["units"],
                    **{f"full_minus_size_{metric}": wide.loc[fold, (metric, "full")] - wide.loc[fold, (metric, "size")]
                       for metric in ("mae", "r2", "mae_skill")}))
    paired = pd.DataFrame(paired)
    paired.to_csv(report / "paired_fold_differences.csv", index=False)
    paired.groupby(["target", "model"])[["full_minus_size_mae", "full_minus_size_r2", "full_minus_size_mae_skill"]].agg(["mean", "std"]).to_csv(report / "ablation_summary.csv")
    errors = predictions.sort_values("absolute_error", ascending=False).groupby(keys, sort=False).head(10)
    errors.to_csv(report / "largest_errors.csv", index=False)
    importance = []
    for path in sorted(run.glob("fold_*/*/*/extra_trees/importance.csv")):
        table = pd.read_csv(path)
        table["fold"] = int(path.parents[3].name.split("_")[-1])
        table["target"], table["feature_set"] = path.parents[2].name, path.parents[1].name
        importance.append(table)
    if importance:
        importance = pd.concat(importance, ignore_index=True)
        importance.to_csv(report / "importance_by_fold.csv", index=False)
        importance.groupby(["target", "feature_set", "feature"]).importance_mean.agg(["mean", "std", "count"]).to_csv(report / "feature_importance.csv")
    plots(experiment, predictions, summary, scores, paired, report)
    city_cases(experiment, predictions, report)
    interpretation(summary, paired, report)
    seal(report)
    return summary


def interpretation(summary, paired, report):
    lines = ["# Observed results", f"Internal development evaluation on {int(summary.iloc[0].cities)} cities and {int(summary.iloc[0].groups)} geographic groups."]
    for target, definition in TARGETS.items():
        part = summary[summary.target.eq(target)]
        baseline = part[part.model.eq("median")].iloc[0].pooled_oof_mae
        lines.append(f"## {definition['name']} ({definition['units']})\n\nTraining-median baseline OOF MAE: {baseline:.2f}.")
        for row in part[part.model.ne("median")].itertuples():
            skill = row.pooled_oof_mae_skill
            description = "undefined baseline-relative skill" if pd.isna(skill) else f"{100 * skill:.1f}% baseline-relative MAE skill"
            lines.append(f"{row.model}/{row.feature_set}: OOF MAE {row.pooled_oof_mae:.2f}; {description}. Negative skill means worse than the median baseline.")
        for name in ("ridge", "extra_trees"):
            table = paired[paired.target.eq(target) & paired.model.eq(name)]
            wins = int(table.full_minus_size_mae.lt(0).sum())
            lines.append(f"{name}: full-minus-size mean fold MAE difference {table.full_minus_size_mae.mean():.2f}; full features have lower MAE in {wins}/{len(table)} folds. This measures added predictive information beyond the four size/coverage summaries.")
        mlp = part[part.model.eq("mlp")].iloc[0].pooled_oof_mae
        for name in ("ridge", "extra_trees"):
            other = part[part.model.eq(name) & part.feature_set.eq("full")].iloc[0].pooled_oof_mae
            lines.append(f"MLP has {'lower' if mlp < other else 'equal' if mlp == other else 'higher'} pooled OOF MAE than full-feature {name} ({mlp:.2f} versus {other:.2f}).")
    path = report / "feature_importance.csv"
    if path.is_file():
        table = pd.read_csv(path)
        top = table[table.target.eq("time_index") & table.feature_set.eq("full")].sort_values("mean", ascending=False).head(5)
        lines.append("Largest mean held-out permutation effects for commute time: " + ", ".join(f"{r.feature} ({r.mean:.2f} minutes MAE increase)" for r in top.itertuples()) + ". Inspect variation across folds; zero/negative effects do not establish usefulness.")
    lines.append("Compare targets using R2 and baseline-relative skill, not raw MAE in different units. Pooled and mean-fold scores use different weighting. Fold SD is descriptive; reused development folds provide no untouched confirmation.")
    lines.append("Permutation importance and the size ablation describe associations, not causal effects. Correlated features can hide/share importance. Covered-node area measures crop coverage, not official city area. Cropped main roads, boundary dead ends, road representation, mismatched city-wide labels, uncertain collection dates, user-contributed Numbeo responses, and unobserved travel demand/public transport limit interpretation. Inspect the graph case studies and largest errors as post-hoc diagnostics only. Editing a drawn graph does not estimate the real causal effect of building a road. Final fitted-all models have no independent evaluation score.")
    (report / "interpretation.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def plots(experiment, predictions, summary, scores, paired, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(report / name, dpi=140)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for axis, (target, definition) in zip(axes, TARGETS.items()):
        axis.hist(experiment["cohort"][target], bins=20)
        axis.set(xlabel=definition["units"], ylabel="Cities", title=definition["name"])
    save(fig, "target_distributions.png")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for column, (target, definition) in enumerate(TARGETS.items()):
        part = summary[summary.target.eq(target)]
        labels = part.model + "/" + part.feature_set
        for axis, metric in zip(axes[:, column], ["mae_skill", "r2"]):
            axis.barh(labels, part[f"{metric}_mean"], xerr=part[f"{metric}_std"].fillna(0), capsize=3)
            axis.axvline(0, color="black", linewidth=.8)
            axis.set(xlabel=f"Fold {metric}: mean +/- descriptive SD", title=definition["name"])
    save(fig, "model_comparison.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, (target, definition) in zip(axes, TARGETS.items()):
        for name, table in paired[paired.target.eq(target)].groupby("model"):
            axis.plot(table.fold, table.full_minus_size_mae, marker="o", label=name)
        axis.axhline(0, color="black", linestyle="--")
        axis.set(title=definition["name"], xlabel="Outer fold", ylabel=f"Full - size MAE ({definition['units']})")
        axis.legend()
    save(fig, "size_vs_full.png")
    for target, definition in TARGETS.items():
        fig, axes = plt.subplots(2, len(COMPARISONS), figsize=(18, 6))
        for column, (feature_set, name) in enumerate(COMPARISONS):
            part = predictions[predictions.target.eq(target) & predictions.model.eq(name) & predictions.feature_set.eq(feature_set)]
            limits = [min(part.actual.min(), part.predicted.min()), max(part.actual.max(), part.predicted.max())]
            axes[0, column].scatter(part.actual, part.predicted, s=10, alpha=.6)
            axes[0, column].plot(limits, limits, "k--", linewidth=.8)
            axes[0, column].set(title=f"{name}/{feature_set}", xlabel=f"Actual ({definition['units']})", ylabel="OOF prediction")
            axes[1, column].scatter(part.predicted, part.residual, s=10, alpha=.6)
            axes[1, column].axhline(0, color="black", linewidth=.8)
            axes[1, column].set(xlabel="OOF prediction", ylabel="Actual - predicted")
        fig.suptitle(definition["name"])
        save(fig, f"diagnostics_{target}.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, (target, definition) in zip(axes, TARGETS.items()):
        for path in sorted(experiment["run"].glob(f"fold_*/{target}/full/mlp/inner_history.csv")):
            history = pd.read_csv(path)
            axis.plot(history.epoch, history.inner_validation_mae, label=path.parents[3].name)
        axis.set(title=definition["name"], xlabel="Epoch", ylabel=f"Inner stopping MAE ({definition['units']})")
        if axis.lines:
            axis.legend(fontsize=7)
    save(fig, "mlp_histories.png")
    path = report / "feature_importance.csv"
    if path.exists():
        importance = pd.read_csv(path)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for axis, (target, definition) in zip(axes, TARGETS.items()):
            table = importance[importance.target.eq(target) & importance.feature_set.eq("full")].nlargest(10, "mean").sort_values("mean")
            axis.barh(table.feature, table["mean"], xerr=table["std"].fillna(0))
            axis.set(title=definition["name"], xlabel=f"Held-out MAE increase ({definition['units']})")
        save(fig, "feature_importance.png")


def city_cases(experiment, predictions, report):
    import networkx as nx
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from shapely import from_wkt

    part = predictions[predictions.target.eq("time_index") & predictions.model.eq("extra_trees") & predictions.feature_set.eq("full")]
    cases = pd.concat([part.nsmallest(2, "absolute_error").assign(case="Smaller OOF error"),
                       part.nlargest(2, "absolute_error").assign(case="Larger OOF error")]).drop_duplicates("city_id")
    cases.to_csv(report / "city_cases.csv", index=False)
    fig, axes = plt.subplots(1, len(cases), figsize=(4 * len(cases), 4), squeeze=False)
    paths = experiment["cohort"].set_index("city_id").graph_path
    for axis, row in zip(axes.flat, cases.itertuples()):
        graph = nx.read_graphml(experiment["root"] / paths.loc[row.city_id], force_multigraph=True)
        segments = []
        for u, v, data in graph.edges(data=True):
            segments.append(list(from_wkt(data["geometry"]).coords) if data.get("geometry") else
                            [(float(graph.nodes[n]["x"]), float(graph.nodes[n]["y"])) for n in (u, v)])
        axis.add_collection(LineCollection(segments, colors="slategray", linewidths=.6))
        axis.autoscale()
        latitude = np.mean([float(d["y"]) for _, d in graph.nodes(data=True)])
        axis.set_aspect(1 / max(np.cos(np.deg2rad(latitude)), .01))
        axis.set_title(f"{row.city}\n{row.case}\nActual {row.actual:.1f}; predicted {row.predicted:.1f} min", fontsize=9)
        axis.set_axis_off()
    fig.suptitle("Post-hoc examples: main-road crops; no road-level congestion estimates")
    fig.tight_layout()
    fig.savefig(report / "city_graph_comparisons.png", dpi=140)
    plt.close(fig)
