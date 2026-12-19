"""Target-aligned graph/attribute audit and training-range diagnostics, without fitting predictors."""

import json

import numpy as np
import pandas as pd

from .data import file_hash, write_json
from .feature_experiment import feature_quality
from .feature_models import FeaturePreprocessor
from .graph_experiment import seal, verify_seal
from .graph_statistics import FEATURE_NAMES
from .followup_reports import compatible_run, consolidate

NAMED_CITIES = ("san_jose__costa_rica", "dhaka__bangladesh", "skopje__north_macedonia")


def run_audit(experiment):
    from .followup_experiment import prepare_attributes
    _, _ = prepare_attributes(experiment)
    report = experiment["run"] / "reports"
    report.mkdir(exist_ok=True)
    statuses, candidates = [], []
    for config in sorted((experiment["root"] / "outputs/commute_structure").glob("*/run.json")):
        try:
            predictions = compatible_run(experiment, config.parent)
            candidates.append((config, predictions))
            statuses.append(dict(run=str(config.parent), status="compatible", reason="Full provenance verified"))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            statuses.append(dict(run=str(config.parent), status="unavailable_or_incompatible", reason=str(exc)))
    # The audit reference is explicitly fingerprinted: newly completed old runs do not
    # silently change the diagnostics of an already sealed audit.
    source = max(candidates, key=lambda item: (item[0].stat().st_mtime_ns, str(item[0]))) if candidates else None
    expected = dict(run=None if source is None else str(source[0].parent),
                    predictions=None if source is None else file_hash(source[0].parent / "reports/oof_predictions.csv"))
    from .graph_experiment import lock_json
    lock_json(report / "reference.json", expected)
    if verify_seal(report):
        return report
    pd.DataFrame(statuses, columns=["run", "status", "reason"]).to_csv(report / "experiment04_compatibility.csv", index=False)
    x, rows = experiment["x"], experiment["cohort"]
    raw = x.reset_index()
    feature_quality(raw).to_csv(report / "feature_quality.csv", index=False)
    x.describe().T.to_csv(report / "feature_distributions.csv")
    correlation = x.corr()
    correlation.to_csv(report / "feature_correlations.csv")
    redundant = [dict(first=a, second=b, correlation=correlation.loc[a, b])
                 for i, a in enumerate(x.columns) for b in x.columns[i+1:] if abs(correlation.loc[a, b]) >= .95]
    pd.DataFrame(redundant, columns=["first", "second", "correlation"]).to_csv(report / "high_feature_correlations.csv", index=False)
    outliers = []
    for fold in experiment["folds"].fold.unique():
        valid_ids = experiment["folds"].loc[experiment["folds"].fold.eq(fold), "city_id"]
        train_ids = rows.loc[~rows.city_id.isin(valid_ids), "city_id"]
        fit, valid = x.loc[train_ids], x.loc[valid_ids]
        preprocessing = FeaturePreprocessor().fit(fit)
        standardized = preprocessing.transform(valid)[:, :len(FEATURE_NAMES)]
        lower, upper = fit.min(), fit.max()
        for i, city in enumerate(valid.index):
            for j, feature in enumerate(x.columns):
                value = valid.iloc[i, j]
                unseen = bool(fit[feature].isna().all() and pd.notna(value))
                outside = bool(pd.notna(value) and (value < lower[feature] or value > upper[feature]))
                if unseen or outside or abs(standardized[i, j]) > 5:
                    outliers.append(dict(city_id=city, fold=int(fold), feature=feature, value=value,
                        train_min=lower[feature], train_max=upper[feature], standardized_value=standardized[i, j],
                        unseen_in_training=unseen, outside_training_range=outside))
    ranges = pd.DataFrame(outliers, columns=["city_id", "fold", "feature", "value", "train_min", "train_max", "standardized_value", "unseen_in_training", "outside_training_range"])
    ranges.to_csv(report / "validation_range_flags.csv", index=False)
    ranges[ranges.city_id.isin(NAMED_CITIES)].to_csv(report / "named_city_range_flags.csv", index=False)
    if source is not None:
        predictions = source[1]
        predictions.sort_values("absolute_error", ascending=False).groupby(["target", "feature_set", "model"], sort=False).head(10).to_csv(report / "experiment04_largest_errors.csv", index=False)
        negative = predictions[predictions.predicted.lt(0)]
        negative.to_csv(report / "experiment04_negative_predictions.csv", index=False)
        negative.merge(ranges, on=["city_id", "fold"], how="left").to_csv(report / "negative_prediction_range_diagnostics.csv", index=False)
        predictions[predictions.city_id.isin(NAMED_CITIES)].to_csv(report / "named_city_errors.csv", index=False)
    graph_cases(experiment, report)
    observations = json.loads((experiment["run"] / "attributes/graph_audits.json").read_text())
    pd.json_normalize(observations).to_csv(report / "graph_coverage_and_quality.csv", index=False)
    reviews = [dict(city_id=r["city_id"], issue="geometry/crop representation review", evidence=f"{r['geometry_review_events']} geometry review events; status={r['quality_status']}", action="Inspect source; no automatic corrections")
               for r in observations if r["geometry_review_events"] or r["quality_status"] == "review"]
    pd.DataFrame(reviews, columns=["city_id", "issue", "evidence", "action"]).to_csv(report / "suspected_data_issues.csv", index=False)
    text = f"# Exploratory audit\n\nValidated all {len(rows)} cities without dropping difficult examples. Coverage decisions are in ../attributes/coverage_decisions.csv.\n\n"
    text += (f"Experiment 04 reference: {source[0].parent}. Largest errors and negative predictions are aligned by city, target and outer fold.\n\n" if source else
             "Experiment 04 complete compatible artifacts are unavailable. No error values were reconstructed from notebook screenshots or hard-coded scores. Copy its complete Drive run to enable these diagnostics.\n\n")
    text += "Range flags use only each outer training fold's min/max and fitted preprocessing. They can suggest extrapolation or rare measurements, but do not establish the cause of an error. Highly correlated features and constant/missing features are descriptive; none are automatically removed. Graph bounds and hulls describe supplied crops, not official urban boundaries. Lane/speed summaries use observed tags with explicit coverage; unknown tags remain unknown. Geometry review events are evidence for inspection, not proof that a source is wrong. All label/graph/matching checks preserve source data. No regression model, feature selection or correction is learned from these audit outputs.\n"
    (report / "interpretation.md").write_text(text, encoding="utf-8")
    seal(report)
    consolidate(experiment)
    return report


def graph_cases(experiment, report):
    import networkx as nx
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from shapely import from_wkt
    rows = experiment["cohort"]
    chosen = rows[rows.city_id.isin(NAMED_CITIES)]
    if chosen.empty:
        chosen = rows.iloc[:3]  # Small synthetic fixtures; no fictitious city labels.
    fig, axes = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 4), squeeze=False)
    for axis, row in zip(axes.flat, chosen.itertuples()):
        graph = nx.read_graphml(experiment["root"] / row.graph_path, force_multigraph=True)
        segments = [list(from_wkt(d["geometry"]).coords) if d.get("geometry") else
                    [(float(graph.nodes[n]["x"]), float(graph.nodes[n]["y"])) for n in (u, v)]
                    for u, v, d in graph.edges(data=True)]
        axis.add_collection(LineCollection(segments, colors="slategray", linewidths=.6))
        axis.autoscale()
        latitude = np.mean([float(d["y"]) for _, d in graph.nodes(data=True)])
        axis.set_aspect(1 / max(np.cos(np.deg2rad(latitude)), .01))
        axis.set_title(f"{row.city}\nObserved commute {row.time_index:.1f} min")
        axis.set_axis_off()
    fig.suptitle("Diagnostic main-road crops; no congestion or causal road-edit estimates")
    fig.tight_layout()
    fig.savefig(report / "named_city_graphs.png", dpi=140)
    plt.close(fig)
