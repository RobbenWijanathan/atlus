"""Complete comparison matrices and provenance-checked cross-experiment reports."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .commute_experiment import check_task
from .commute_models import COMPARISONS, TARGETS
from .commute_reports import mae_skill, target_metrics
from .data import fingerprint, write_json
from .graph_experiment import lock_json, seal, verify_seal


def validate_predictions(experiment, predictions, pairs):
    keys = ["target", "feature_set", "model"]
    expected = {(t, f, m) for t in TARGETS for f, m in pairs}
    if (set(map(tuple, predictions[keys].drop_duplicates().to_numpy())) != expected
            or predictions.duplicated([*keys, "city_id"]).any()
            or len(predictions) != len(experiment["cohort"]) * len(expected)):
        raise ValueError("Incomplete/duplicate target/model/city comparison matrix")
    for (target, features, model, fold), table in predictions.groupby([*keys, "fold"]):
        ids = experiment["folds"].loc[experiment["folds"].fold.eq(fold), "city_id"]
        rows = experiment["cohort"].set_index("city_id").loc[ids].reset_index()
        check_task(table, rows, target, features, model, fold)
        if model == "median":
            train = experiment["cohort"].loc[~experiment["cohort"].city_id.isin(ids)]
            if not np.allclose(table.predicted, train[target].median(), rtol=0, atol=1e-10):
                raise ValueError("Baseline is not the matching outer-training median")


def scores_and_summary(predictions):
    records, summaries = [], []
    for keys, table in predictions.groupby(["target", "feature_set", "model", "fold"], sort=True):
        target, features, model, fold = keys
        baseline = predictions[predictions.target.eq(target) & predictions.fold.eq(fold) & predictions.model.eq("median")]
        values = target_metrics(table.actual, table.predicted)
        denominator = np.abs(baseline.actual - baseline.predicted).mean()
        records.append(dict(target=target, feature_set=features, model=model, fold=int(fold),
            units=TARGETS[target]["units"], cities=len(table), **values,
            mae_skill=mae_skill(values["mae"], denominator), negative_predictions=int(table.predicted.lt(0).sum())))
    scores = pd.DataFrame(records)
    for (target, features, model), table in predictions.groupby(["target", "feature_set", "model"], sort=True):
        part = scores[scores.target.eq(target) & scores.feature_set.eq(features) & scores.model.eq(model)]
        baseline = predictions[predictions.target.eq(target) & predictions.model.eq("median")]
        record = dict(target=target, feature_set=features, model=model, units=TARGETS[target]["units"], cities=len(table),
                      negative_predictions=int(table.predicted.lt(0).sum()))
        for field in ("mae", "rmse", "r2", "mae_skill"):
            record.update({field + "_mean": part[field].mean(), field + "_std": part[field].std(),
                           field + "_defined_folds": int(part[field].notna().sum())})
        record.update({"pooled_oof_" + k: v for k, v in target_metrics(table.actual, table.predicted).items()})
        record["pooled_oof_mae_skill"] = mae_skill(record["pooled_oof_mae"], np.abs(baseline.actual - baseline.predicted).mean())
        summaries.append(record)
    return scores, pd.DataFrame(summaries)


def references(experiment_id, model):
    if experiment_id == "06":
        return "et_squared"
    if experiment_id == "07":
        return model.replace("_enriched", "_original") if model.endswith("_enriched") else None
    return "mlp_reference"


def make_reports(experiment, predictions, specs):
    validate_predictions(experiment, predictions, [(s["feature_set"], s["model"]) for s in specs])
    run = experiment["run"]
    report = run / "reports"
    report.mkdir(exist_ok=True)
    lock_json(report / "inputs.json", dict(predictions=fingerprint(predictions.to_dict("records"))))
    if verify_seal(report):
        return pd.read_csv(report / "model_comparison.csv")
    scores, summary = scores_and_summary(predictions)
    predictions.to_csv(report / "oof_predictions.csv", index=False)
    scores.to_csv(report / "fold_metrics.csv", index=False)
    summary.to_csv(report / "model_comparison.csv", index=False)
    paired = []
    for row in scores.itertuples():
        reference = references(experiment["experiment_id"], row.model)
        if row.model in ("median", reference) or reference is None:
            continue
        base = scores[scores.target.eq(row.target) & scores.fold.eq(row.fold) & scores.model.eq(reference)].iloc[0]
        paired.append(dict(target=row.target, model=row.model, feature_set=row.feature_set, reference=reference,
            fold=row.fold, mae_difference=row.mae - base.mae,
            r2_difference=None if pd.isna(row.r2) or pd.isna(base.r2) else row.r2 - base.r2,
            skill_difference=None if pd.isna(row.mae_skill) or pd.isna(base.mae_skill) else row.mae_skill - base.mae_skill))
    paired = pd.DataFrame(paired, columns=["target", "model", "feature_set", "reference", "fold", "mae_difference", "r2_difference", "skill_difference"])
    paired.to_csv(report / "paired_fold_differences.csv", index=False)
    predictions.sort_values("absolute_error", ascending=False).groupby(["target", "feature_set", "model"], sort=False).head(10).to_csv(report / "largest_errors.csv", index=False)
    extreme = []
    for (target, features, model), table in predictions.groupby(["target", "feature_set", "model"]):
        lower, upper = (25., 45.) if target == "time_index" else (100., 240.)
        for label, mask in [("lower_tail", table.actual.le(lower)), ("upper_tail", table.actual.ge(upper))]:
            part = table[mask]
            extreme.append(dict(target=target, feature_set=features, model=model, region=label, cities=len(part),
                threshold=lower if label == "lower_tail" else upper,
                mae=part.absolute_error.mean(), mean_residual=part.residual.mean()))
    pd.DataFrame(extreme).to_csv(report / "tail_errors.csv", index=False)
    predictions[predictions.city_id.isin(["san_jose__costa_rica", "dhaka__bangladesh", "skopje__north_macedonia"])].to_csv(report / "named_city_errors.csv", index=False)
    importance = []
    for path in sorted(run.glob("fold_*/*/*/importance.csv")):
        table = pd.read_csv(path)
        table["fold"] = int(path.parents[2].name.split("_")[-1])
        table["target"], table["model"] = path.parents[1].name, path.parent.name
        importance.append(table)
    if importance:
        importance = pd.concat(importance, ignore_index=True)
        importance.to_csv(report / "importance_by_fold.csv", index=False)
        importance.groupby(["target", "model", "feature"])["mean"].agg(["mean", "std", "count"]).to_csv(report / "feature_importance.csv")
    lines = [f"# Experiment {experiment['experiment_id']}: observed internal results",
             f"All {len(experiment['cohort'])} cities use the same geographic folds. Time Index remains primary."]
    for target in TARGETS:
        for row in summary[summary.target.eq(target)].itertuples():
            skill = "undefined" if pd.isna(row.pooled_oof_mae_skill) else f"{100*row.pooled_oof_mae_skill:.1f}%"
            lines.append(f"{target}/{row.model}: OOF MAE {row.pooled_oof_mae:.3f} {row.units}; baseline-relative skill {skill}; {row.negative_predictions} negative predictions.")
        for (model, reference), table in paired[paired.target.eq(target)].groupby(["model", "reference"]):
            difference = table.mae_difference.mean()
            outcome = "improved" if difference < -1e-12 else "worsened" if difference > 1e-12 else "tied"
            lines.append(f"{target}: {model} {outcome} versus {reference}; mean fold MAE difference {difference:.3f}; lower MAE in {int(table.mae_difference.lt(0).sum())}/{len(table)} folds.")
    if experiment["experiment_id"] == "07":
        lines.append((run / "attributes/coverage_decisions.csv").read_text())
        lines.append("Inactive attribute families are omitted by coverage rules, not by target performance. Compare enriched/original rows only within the same model.")
    lines.append("All predefined comparisons are retained. Fold SD is descriptive; the five folds share training data and are not independent significance-test samples. Further model selection on reused development data requires new external confirmation. Compare targets by skill/R2 rather than native-unit errors. Zero baseline MAE makes skill undefined; constant validation targets make R2 undefined.")
    lines.append("Tail thresholds (commute <=25/>=45 minutes; Traffic Index <=100/>=240) and named-city cases are descriptive diagnostics, never tuning criteria. Negative predictions signal extrapolation issues. Do not remove difficult cities to improve scores. Feature importance has no causal direction and correlated predictors can share/hide importance. Cropped main roads, user-contributed city labels, uncertain dates and missing demand/mode information limit interpretation; editing a drawn graph does not estimate real road-construction effects. Final fitted-all models have no independent score.")
    (report / "interpretation.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    write_json(report / "metrics.json", dict(summary=json.loads(summary.to_json(orient="records")), folds=json.loads(scores.to_json(orient="records"))))
    diagnostic_plots(predictions, summary, paired, report)
    seal(report)
    return summary


def diagnostic_plots(predictions, summary, paired, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for target, definition in TARGETS.items():
        part = summary[summary.target.eq(target)]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for axis, field in zip(axes, ("mae_skill", "r2")):
            axis.barh(part.model, part[field + "_mean"], xerr=part[field + "_std"].fillna(0))
            axis.axvline(0, color="black", linewidth=.7)
            axis.set(xlabel=f"Fold {field}: mean +/- descriptive SD", title=definition["name"])
        fig.tight_layout()
        fig.savefig(report / f"comparison_{target}.png", dpi=130)
        plt.close(fig)
        models = part.model.tolist()
        fig, axes = plt.subplots(2, len(models), figsize=(3 * len(models), 6), squeeze=False)
        for i, name in enumerate(models):
            block = predictions[predictions.target.eq(target) & predictions.model.eq(name)]
            limits = [min(block.actual.min(), block.predicted.min()), max(block.actual.max(), block.predicted.max())]
            axes[0, i].scatter(block.actual, block.predicted, s=10, alpha=.5)
            axes[0, i].plot(limits, limits, "k--", linewidth=.7)
            axes[0, i].set(title=name, xlabel=f"Actual ({definition['units']})", ylabel="OOF prediction")
            axes[1, i].scatter(block.actual, block.residual, s=10, alpha=.5)
            axes[1, i].axhline(0, color="black", linewidth=.7)
            axes[1, i].set(xlabel="Actual", ylabel="Actual - predicted")
        fig.tight_layout()
        fig.savefig(report / f"residuals_{target}.png", dpi=130)
        plt.close(fig)


def compatible_run(experiment, directory):
    """Read results only when complete, sealed and exactly aligned; never intersect cities."""
    directory = Path(directory)
    config = json.loads((directory / "run.json").read_text())
    expected = experiment["cohort"].sort_values("city_id").reset_index(drop=True)
    recorded = pd.DataFrame(config["cohort"]).loc[:, expected.columns].sort_values("city_id").reset_index(drop=True)
    if not recorded.equals(expected):
        raise ValueError("Different city cohort, target values, graph hashes or groups")
    for key in ("cv_folds", "seed", "inner_fraction", "centrality_samples"):
        if config["settings"][key] != experiment["settings"][key]:
            raise ValueError(f"Different protocol setting: {key}")
    current = packages_for_comparison()
    if any(config["packages"].get(k) != v for k, v in current.items()):
        raise ValueError("Different extraction/model package versions")
    old = config.get("experiment") is None
    prep = directory / "preparation" if old else directory
    from .graph_statistics import feature_schema
    schema = json.loads((prep / "feature_schema.json").read_text()) if old else config["schema"]
    if schema != feature_schema():
        raise ValueError("Different original graph-feature definitions/order")
    folds = pd.read_csv(prep / "folds.csv", keep_default_na=False)
    if not folds.equals(experiment["folds"]):
        raise ValueError("Different outer folds")
    if old and not verify_seal(prep):
        raise ValueError("Experiment 04 preparation is incomplete")
    if not verify_seal(directory / "reports"):
        raise ValueError("Completed sealed reports unavailable")
    predictions = pd.read_csv(directory / "reports/oof_predictions.csv", float_precision="round_trip")
    pairs = COMPARISONS if old else [(s["feature_set"], s["model"]) for s in json.loads((directory / "comparisons.json").read_text())]
    validate_predictions(experiment, predictions, pairs)
    for target in TARGETS:
        for features, model in pairs:
            for fold in experiment["folds"].fold.unique():
                task = directory / f"fold_{fold}" / target
                task = task / features / model if old else task / model
                if not verify_seal(task):
                    raise ValueError("Incomplete/tampered fold model artifacts")
                saved = pd.read_csv(task / "predictions.csv", float_precision="round_trip").sort_values("city_id")
                table = predictions[predictions.target.eq(target) & predictions.model.eq(model) & predictions.feature_set.eq(features) & predictions.fold.eq(fold)].sort_values("city_id")
                if not np.array_equal(saved.predicted.to_numpy(), table.predicted.to_numpy()):
                    raise ValueError("OOF predictions differ from sealed task predictions")
    return predictions


def packages_for_comparison():
    from .feature_experiment import packages
    return packages()


def consolidate(experiment):
    from .followup_experiment import OUTPUTS
    statuses, tables, fold_tables = [], [], []
    for kind in ("commute_structure", OUTPUTS["06"], OUTPUTS["07"], OUTPUTS["08"]):
        directories = sorted((experiment["root"] / "outputs" / kind).glob("*/run.json"))
        if not directories:
            statuses.append(dict(experiment=kind, run="", status="missing", reason="No saved run; notebook outputs alone are insufficient"))
        for config in directories:
            try:
                predictions = compatible_run(experiment, config.parent)
                scores, summary = scores_and_summary(predictions)
                summary["experiment"], summary["run"] = kind, config.parent.name
                scores["experiment"], scores["run"] = kind, config.parent.name
                tables.append(summary)
                fold_tables.append(scores)
                statuses.append(dict(experiment=kind, run=config.parent.name, status="compatible", reason="Exact complete cohort, folds, packages and sealed predictions verified"))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                statuses.append(dict(experiment=kind, run=config.parent.name, status="unavailable_or_incompatible", reason=str(exc)))
    protocol = fingerprint(dict(cohort=experiment["cohort"].to_dict("records"), folds=experiment["folds"].to_dict("records")))[:12]
    path = experiment["root"] / "outputs/followup_comparison" / ("protocol_" + protocol)
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(statuses).to_csv(path / "run_compatibility.csv", index=False)
    findings = []
    if tables:
        complete = pd.concat(tables, ignore_index=True)
        complete["rank_within_target"] = complete.groupby("target").pooled_oof_mae.rank(method="min")
        complete.sort_values(["target", "pooled_oof_mae", "experiment", "run"]).to_csv(path / "all_model_comparisons.csv", index=False)
        plot_comparison(complete, path)
        folds = pd.concat(fold_tables, ignore_index=True)
        reference_rows = folds[folds.experiment.eq("commute_structure") & folds.feature_set.eq("full") & folds.model.isin(["extra_trees", "mlp"])]
        deltas = []
        for (reference_run, target, reference_model), reference in reference_rows.groupby(["run", "target", "model"]):
            current = folds[folds.target.eq(target) & ~folds.experiment.eq("commute_structure")]
            for (kind, run, model, features), part in current.groupby(["experiment", "run", "model", "feature_set"]):
                aligned = part.set_index("fold").loc[reference.fold]
                difference = aligned.mae.to_numpy() - reference.mae.to_numpy()
                for fold, delta in zip(reference.fold, difference):
                    deltas.append(dict(target=target, experiment=kind, run=run, model=model, feature_set=features,
                        reference_run=reference_run, reference_model=reference_model, fold=int(fold), mae_difference=float(delta)))
                mean = float(difference.mean())
                outcome = "improved" if mean < -1e-12 else "worsened" if mean > 1e-12 else "tied"
                if model != "median":
                    findings.append(f"{target}: {kind}/{run}/{model} {outcome} versus 04/{reference_run}/{reference_model}; mean fold MAE difference {mean:.3f} {TARGETS[target]['units']}; lower MAE in {int((difference < 0).sum())}/{len(difference)} folds.")
        pd.DataFrame(deltas, columns=["target", "experiment", "run", "model", "feature_set", "reference_run", "reference_model", "fold", "mae_difference"]).to_csv(path / "paired_vs_experiment04.csv", index=False)
        if reference_rows.empty:
            findings.append("Experiment 04 compatible artifacts are unavailable; no historical improvement claims are made.")
    (path / "interpretation.md").write_text("# Consolidated internal development comparisons\n\nAll compatible completed runs and predefined rows are retained; recency and performance never filter the matrix. Incompatible/missing runs are listed with reasons. Rank is a prototype-development aid, not an unbiased estimate after model selection. Time Index remains primary. Compare feature/model changes within their controlled experiments; related targets are not independent replications. No untouched test set or causal road-edit effects are claimed.\n\n" + "\n\n".join(findings) + "\n", encoding="utf-8")
    write_json(path / "sources.json", statuses)
    print("Consolidated report:", path)
    return path


def plot_comparison(complete, path):
    import matplotlib.pyplot as plt
    for target, frame in complete.groupby("target"):
        frame = frame.sort_values("pooled_oof_mae_skill")
        labels = frame.experiment + "/" + frame.model + "/" + frame.feature_set + "/" + frame.run.str[-6:]
        fig, ax = plt.subplots(figsize=(12, max(4, len(frame) * .3)))
        ax.barh(labels, frame.pooled_oof_mae_skill)
        ax.axvline(0, color="black", linewidth=.7)
        ax.set(xlabel="Pooled OOF MAE skill; internal development estimates", title=target)
        fig.tight_layout()
        fig.savefig(path / f"all_models_{target}.png", dpi=130)
        plt.close(fig)
