"""Country-transfer experiments for the supplied Numbeo Traffic Index."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import file_hash, write_json
from .graph_statistics import FEATURE_NAMES, SPECS, cached_features, extraction_code_hash

SEED = 42
SAMPLES = 128
TARGET = "traffic_index"
CONTEXT = ("population", "population_density_people_per_km2")
QUANTITY_LOG = ("node_count", "junction_count", "physical_length_km", "covered_node_hull_area_km2")
QUANTITY = QUANTITY_LOG + ("motorway_length_fraction", "trunk_length_fraction",
                           "primary_length_fraction", "unknown_length_fraction")
LAYOUT = ("dead_end_fraction", "four_plus_fraction", "largest_strong_fraction",
          "topology_bridge_fraction", "cycle_rank_per_node", "circuity_mean")
PATHS = ("sampled_reachable_path_p90_m", "sampled_in_reachability_mean", "sampled_betweenness_p90")
PANELS = {
    "context": CONTEXT,
    "quantity": CONTEXT + QUANTITY,
    "layout": CONTEXT + QUANTITY + LAYOUT,
    "paths": CONTEXT + QUANTITY + PATHS,
    "layout_paths": CONTEXT + QUANTITY + LAYOUT + PATHS,
    "graph47": FEATURE_NAMES,
}
MODEL_PANELS = ("quantity", "layout", "paths", "layout_paths")
RAW_COMPONENTS = ("Time Index(in minutes)", "Time Exp. Index", "CO2 Emission Index", "Inefficiency Index")
COMPONENTS = ("commute_time_contribution", "emissions_contribution", "inefficiency_contribution")
INPUTS = ("processed/city_manifest.csv", "processed/context_features.csv", "traffic_index.csv",
          "numbeo_traffic_index.csv")


@dataclass(frozen=True)
class Model:
    family: str
    settings: tuple


RIDGE = Model("ridge", (4,))
TREES = Model("extra_trees", (3,))
HEAD = Model("hist_gradient_boosting", (3, 80))
GRID = (
    *(Model("ridge", (alpha,)) for alpha in (1, 4, 16)),
    *(Model("extra_trees", (leaf,)) for leaf in (3, 8)),
    *(Model("hist_gradient_boosting", pair) for pair in product((3, 7), (80, 160))),
)


def load_cohort(root):
    manifest, context, catalog, labels = (pd.read_csv(root / path, keep_default_na=False) for path in INPUTS)
    cohort = manifest.loc[manifest.context_eligible.eq(True), [
        "city_id", "city", "country", "split_group", "graph_path", "graph_sha256", TARGET,
    ]].merge(context, on="city_id", validate="one_to_one")
    if len(cohort) != 189 or cohort.country.nunique() != 79 or len(context) != len(cohort):
        raise ValueError("Expected the frozen 189-city context cohort in 79 countries")
    cohort = cohort.merge(catalog[["city_id", "City"]], on="city_id", validate="one_to_one")
    cohort = cohort.merge(labels[["City", "Traffic Index", *RAW_COMPONENTS]], on="City", validate="one_to_one")
    if len(cohort) != 189 or not cohort[TARGET].eq(cohort["Traffic Index"]).all():
        raise ValueError("Source target join changed the frozen cohort")
    if not np.isfinite(cohort[list(CONTEXT)].to_numpy()).all() or (cohort[list(CONTEXT)] <= 0).any().any():
        raise ValueError("Context fields must be finite and strictly positive")
    components = cohort[list(RAW_COMPONENTS)].to_numpy(dtype=float)
    if not np.isfinite(components).all() or (components < 0).any():
        raise ValueError("Component labels must be finite and nonnegative")
    time, time_exp, emissions, inefficiency = components.T
    cohort[list(COMPONENTS)] = np.column_stack((time + np.sqrt(time_exp), np.sqrt(emissions), np.sqrt(inefficiency)))
    if (cohort[list(COMPONENTS)].sum(axis=1) - cohort[TARGET]).abs().max() > .10:
        raise ValueError("Component reconstruction exceeds the audited rounding tolerance")
    return cohort.sort_values("city_id").set_index("city_id")


def extract_city(task):
    path, cache, city_id, graph_hash = task
    raw = path.read_bytes()
    if sha256(raw).hexdigest() == graph_hash:
        features, _ = cached_features(path, cache, city_id, graph_hash, samples=SAMPLES, seed=SEED)
        return city_id, features, False

    # A Windows checkout can replace committed LF bytes with CRLF. Only
    # accept the substitution when it restores the exact recorded bytes.
    canonical = raw.replace(b"\r\n", b"\n")
    if sha256(canonical).hexdigest() != graph_hash:
        raise ValueError(f"Changed graph: {city_id}; review data before starting a new run")
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as folder:
        staged = Path(folder) / path.name
        staged.write_bytes(canonical)
        features, _ = cached_features(staged, cache, city_id, graph_hash, samples=SAMPLES, seed=SEED)
    return city_id, features, True


def graph_features(root, cohort, cache, workers):
    tasks = [(root / row.graph_path, cache, city_id, row.graph_sha256)
             for city_id, row in cohort.iterrows()]
    if workers == 1:
        records, normalized = collect_features(map(extract_city, tasks), len(tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records, normalized = collect_features(pool.map(extract_city, tasks), len(tasks))
    features = pd.DataFrame.from_dict(records, orient="index", columns=FEATURE_NAMES).astype(float)
    if np.isinf(features.to_numpy()).any():
        raise ValueError("Infinite graph feature")
    return features.rename_axis("city_id"), normalized


def collect_features(results, total):
    records, normalized = {}, []
    for number, (city_id, features, was_normalized) in enumerate(results, 1):
        records[city_id] = features
        if was_normalized:
            normalized.append(city_id)
        if number % 20 == 0 or number == total:
            print(f"Validated graph features {number}/{total}", flush=True)
    return records, normalized


def country_folds(country, n_folds):
    counts = country.value_counts().to_dict()
    cities, groups = [0] * n_folds, [0] * n_folds
    assignment = {}
    for name in sorted(counts, key=lambda name: (-counts[name], name)):
        fold = min(range(n_folds), key=lambda f: (len(counts) * cities[f] + len(country) * groups[f], f))
        assignment[name] = fold
        cities[fold] += counts[name]
        groups[fold] += 1
    return country.map(assignment).rename("fold")


def validate_folds(cohort, folds, n_folds, *, country_disjoint):
    groups = ["split_group", "country"] if country_disjoint else ["split_group"]
    if not folds.index.equals(cohort.index) or set(folds) != set(range(n_folds)):
        raise ValueError("Incomplete or misaligned folds")
    for group in groups:
        if folds.groupby(cohort[group]).nunique().max() != 1:
            raise ValueError(f"{group} crosses folds")


def metro_folds(cohort):
    folds = pd.Series(-1, index=cohort.index, name="fold")
    for fold, (_, held_out) in enumerate(GroupKFold(5).split(cohort, groups=cohort.split_group)):
        folds.iloc[held_out] = fold
    validate_folds(cohort, folds, 5, country_disjoint=False)
    return folds


def country_weights(country):
    weights = 1 / country.map(country.value_counts()).to_numpy()
    return weights / weights.mean()


def weighted_quantile(values, weights, fraction):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    threshold = fraction * weights.sum() - 1e-12 * weights.sum()
    return float(values[order[np.searchsorted(cumulative, threshold)]])


def transform_panels(graph, context):
    design = context.join(graph, validate="one_to_one")
    small_log = [*QUANTITY_LOG, PATHS[0]]
    small = design.copy()
    small[list(CONTEXT)] = np.log(small[list(CONTEXT)])
    small[small_log] = np.log1p(small[small_log])
    panels = {name: small.loc[:, list(columns)] for name, columns in PANELS.items() if name != "graph47"}
    legacy_log = [spec[0] for spec in SPECS if spec[-1]]
    panels["graph47"] = graph.copy()
    panels["graph47"][legacy_log] = np.log1p(graph[legacy_log])
    return panels


def preprocess(panel, train, test):
    fit, held_out = panel.loc[train], panel.loc[test]
    medians = fit.median()
    if medians.isna().any():
        raise ValueError(f"Entire predictor missing in training fold: {medians.index[medians.isna()].tolist()}")
    fit = fit.fillna(medians)
    scaler = StandardScaler().fit(fit)
    return scaler.transform(fit), scaler.transform(held_out.fillna(medians))


def estimator(spec):
    if spec.family == "ridge":
        return Ridge(alpha=spec.settings[0])
    if spec.family == "extra_trees":
        return ExtraTreesRegressor(n_estimators=500, min_samples_leaf=spec.settings[0],
                                   max_features=1.0, random_state=SEED, n_jobs=1)
    leaves, iterations = spec.settings
    return HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=leaves,
                                         max_iter=iterations, min_samples_leaf=10,
                                         learning_rate=.05, l2_regularization=1,
                                         early_stopping=False, random_state=SEED)


def fit_predict(spec, arrays, y_train, weights):
    fit, held_out = arrays
    return estimator(spec).fit(fit, y_train, sample_weight=weights).predict(held_out)


def predict_heads(arrays, training_labels, weights):
    return np.column_stack([
        np.maximum(0, fit_predict(HEAD, arrays, training_labels[column], weights))
        for column in COMPONENTS
    ])


def run_reference(cohort, panels, folds, protocol):
    predictions = []
    for fold in range(5):
        train, test = folds.index[folds.ne(fold)], folds.index[folds.eq(fold)]
        weights = country_weights(cohort.loc[train, "country"])
        target = cohort.loc[train, TARGET]
        fit = preprocess(panels["graph47"], train, test)
        values = {"median": weighted_quantile(target.to_numpy(), weights, .5),
                  "graph47_extra_trees": fit_predict(TREES, fit, target, weights)}
        predictions.append(pd.DataFrame(values, index=test).assign(fold=fold, protocol=protocol))
    return pd.concat(predictions)


def select_candidates(cohort, panels, folds):
    y = cohort[TARGET]
    country = cohort.country
    direct = {(panel, spec): pd.Series(index=cohort.index, dtype=float)
              for panel, spec in product(MODEL_PANELS, GRID)}
    component = {panel: pd.Series(index=cohort.index, dtype=float) for panel in MODEL_PANELS}
    for fold in range(4):
        train, test = folds.index[folds.ne(fold)], folds.index[folds.eq(fold)]
        weights = country_weights(country.loc[train])
        for panel in MODEL_PANELS:
            arrays = preprocess(panels[panel], train, test)
            for spec in GRID:
                direct[panel, spec].loc[test] = fit_predict(spec, arrays, y.loc[train], weights)
            component[panel].loc[test] = predict_heads(arrays, cohort.loc[train, list(COMPONENTS)], weights).sum(axis=1)
    weights = country_weights(country)
    scores = []

    def record(panel, spec, blend, prediction):
        error = (y - prediction).abs().to_numpy()
        if not np.isfinite(error).all():
            raise ValueError("Incomplete inner predictions")
        scores.append(dict(panel=panel, model=spec, blend=blend,
                           inner_mae=float(np.average(error, weights=weights))))

    for (panel, spec), prediction in direct.items():
        for blend in (0, .25, .5, .75):
            record(panel, spec, blend, (1 - blend) * prediction + blend * component[panel])
    for panel, prediction in component.items():
        record(panel, None, 1, prediction)

    def order(row):
        panel, model = row["panel"], row["model"]
        return (row["inner_mae"], len(PANELS[panel]), row["blend"],
                GRID.index(model) if model else len(GRID), MODEL_PANELS.index(panel))

    direct_scores = [row for row in scores if row["blend"] == 0]
    selected = {"selected_direct": min(direct_scores, key=order), "selected_full": min(scores, key=order)}
    for family in dict.fromkeys(spec.family for spec in GRID):
        selected[f"selected_{family}"] = min(
            (row for row in direct_scores if row["model"].family == family), key=order,
        )
    selected["selected_components"] = min((row for row in scores if row["blend"] == 1), key=order)
    return selected, scores


def serialize_choice(choice):
    return {**choice, "model": asdict(choice["model"]) if choice["model"] else None}


def run_candidates(cohort, panels, outer):
    outer_predictions, inner_map, selection, tuning, component_details = [], [], [], [], []
    for fold in range(5):
        train, test = outer.index[outer.ne(fold)], outer.index[outer.eq(fold)]
        training = cohort.loc[train]
        inner = country_folds(training.country, 4)
        validate_folds(training, inner, 4, country_disjoint=True)
        inner_map.append(inner.rename("inner_fold").to_frame().assign(outer_fold=fold))
        selected, scores = select_candidates(training, panels, inner)
        tuning.extend(dict(outer_fold=fold, **serialize_choice(row)) for row in scores)
        selection.extend(dict(outer_fold=fold, procedure=name, **serialize_choice(row))
                         for name, row in selected.items())

        weights = country_weights(training.country)
        target = training[TARGET]
        values = {"median": weighted_quantile(target.to_numpy(), weights, .5)}
        fixed = {
            "context_ridge": ("context", RIDGE), "quantity_ridge": ("quantity", RIDGE),
            "layout_ridge": ("layout", RIDGE), "quantity_extra_trees": ("quantity", TREES),
            "layout_extra_trees": ("layout", TREES),
        }
        arrays = {panel: preprocess(panels[panel], train, test) for panel in ("context", *MODEL_PANELS)}
        for name, (panel, spec) in fixed.items():
            values[name] = fit_predict(spec, arrays[panel], target, weights)
        heads = {}
        for name, row in selected.items():
            panel, spec, blend = row["panel"], row["model"], row["blend"]
            if blend and panel not in heads:
                heads[panel] = predict_heads(arrays[panel], training[list(COMPONENTS)], weights)
            prediction = (1 - blend) * fit_predict(spec, arrays[panel], target, weights) if spec else 0
            values[name] = prediction + blend * heads[panel].sum(axis=1) if blend else prediction
        result = pd.DataFrame(values, index=test).assign(fold=fold)
        feature_panel = panels[selected["selected_full"]["panel"]]
        train_features, held_features = feature_panel.loc[train], feature_panel.loc[test]
        result["features_outside_training_range"] = (
            held_features.lt(train_features.min()) | held_features.gt(train_features.max())
        ).sum(axis=1)
        outer_predictions.append(result)
        panel = selected["selected_components"]["panel"]
        detail = pd.DataFrame(heads[panel], index=test, columns=[f"predicted_{name}" for name in COMPONENTS])
        for column in COMPONENTS:
            detail[f"median_{column}"] = weighted_quantile(training[column].to_numpy(), weights, .5)
        component_details.append(detail.assign(fold=fold, panel=panel))
        print(f"Completed country fold {fold + 1}/5 ({len(test)} held-out cities)", flush=True)
    return (pd.concat(outer_predictions), pd.concat(inner_map), selection, tuning, pd.concat(component_details))


def metric_table(predictions, cohort, model_columns):
    observed = cohort.loc[predictions.index, TARGET].to_numpy()
    weight = country_weights(cohort.loc[predictions.index, "country"])
    tail = observed >= 240
    rows = []
    for model in model_columns:
        predicted = predictions[model].to_numpy()
        if not np.isfinite(predicted).all():
            raise ValueError(f"Invalid predictions: {model}")
        residual = observed - predicted
        error = np.abs(residual)
        flagged = predicted >= 240
        rows.append(dict(
            model=model, cities=len(error), country_mae=np.average(error, weights=weight),
            city_mae=error.mean(), country_p90=weighted_quantile(error, weight, .9),
            **{f"within_{band}": np.average(error <= band, weights=weight) for band in (10, 20, 30)},
            high_index_cities=int(tail.sum()), high_index_mae=error[tail].mean(),
            high_index_mean_residual=residual[tail].mean(), high_index_flagged=int(flagged.sum()),
            high_index_true_positives=int((tail & flagged).sum()),
        ))
    return pd.DataFrame(rows).sort_values("country_mae")


def paired_report(predictions, cohort, pairs):
    observed = cohort.loc[predictions.index, TARGET]
    country = cohort.loc[predictions.index, "country"]
    errors = predictions[[*dict.fromkeys(name for pair in pairs for name in pair)]].sub(observed, axis=0).abs()
    by_country = errors.groupby(country).mean()
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(by_country), size=(10000, len(by_country)))
    results = []
    for baseline, candidate in pairs:
        difference = by_country[baseline] - by_country[candidate]
        boot = difference.to_numpy()[samples].mean(axis=1)
        gain = difference.mean()
        influential = ((difference.sum() - difference) / (len(difference) - 1) - gain).abs().idxmax()
        results.append(dict(
            baseline=baseline, candidate=candidate, gain=gain, relative_gain=gain / by_country[baseline].mean(),
            interval_low=np.quantile(boot, .025), interval_high=np.quantile(boot, .975),
            countries_helped=int((difference > 0).sum()), countries_hurt=int((difference < 0).sum()),
            gain_without_us=difference.drop("United States").mean(),
            influential_country=influential, gain_without_influential=difference.drop(influential).mean(),
        ))
    return by_country, pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("dataset/outputs/traffic-index-accuracy/run"))
    parser.add_argument("--cache", type=Path, default=Path("dataset/outputs/traffic-index-accuracy/cache"))
    parser.add_argument("--workers", type=int, default=1, help="Graph extraction processes")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cohort = load_cohort(args.dataset)
    graph, normalized = graph_features(args.dataset, cohort, args.cache, args.workers)
    if args.extract_only:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    panels = transform_panels(graph, cohort[list(CONTEXT)])
    outer = country_folds(cohort.country, 5)
    validate_folds(cohort, outer, 5, country_disjoint=True)
    metro = metro_folds(cohort)
    folds = cohort[["country", "split_group", "graph_sha256"]].assign(country_fold=outer, metro_fold=metro)
    folds.to_csv(args.output / "outer_folds.csv")
    metadata = dict(
        input_hashes={path: file_hash(args.dataset / path) for path in INPUTS},
        runner_sha256=file_hash(Path(__file__)), extractor_hash=extraction_code_hash(),
        versions={name: version(name) for name in (
            "numpy", "pandas", "scikit-learn", "scipy", "networkx", "shapely", "pyproj", "threadpoolctl",
        )},
        python=platform.python_version(), seed=SEED, route_samples=SAMPLES,
        graphs_restored_from_checkout_crlf=normalized,
        panels=PANELS, grid=[asdict(spec) for spec in GRID], threads=1,
    )
    write_json(args.output / "manifest.json", metadata)
    graph.isna().sum().rename("missing").to_csv(args.output / "graph_feature_missing.csv")
    with threadpool_limits(limits=1):
        references = [run_reference(cohort, panels, folds, name)
                      for folds, name in ((outer, "country"), (metro, "metro"))]
        reference = pd.concat(references)
        joined_reference = reference.join(cohort[["city", "country", TARGET]])
        joined_reference.to_csv(args.output / "experiment_0_predictions.csv")
        reference_metrics = pd.concat([
            metric_table(rows, cohort, ["median", "graph47_extra_trees"]).assign(protocol=protocol)
            for protocol, rows in reference.groupby("protocol")
        ])
        reference_metrics.to_csv(args.output / "experiment_0_metrics.csv", index=False)
        seen = [dict(fold=int(fold), held_out_cities=len(rows),
                     cities_with_country_in_training=int(rows.country.isin(folds.loc[metro.ne(fold), "country"]).sum()))
                for fold, rows in folds.groupby("metro_fold")]
        write_json(args.output / "metro_country_overlap.json", seen)
        print("Completed Experiment 0; running nested country selection", flush=True)
        predictions, inner, settings, tuning, component_details = run_candidates(cohort, panels, outer)
    if not predictions.index.is_unique or set(predictions.index) != set(cohort.index):
        raise ValueError("Expected exactly one outer prediction per eligible city")
    predictions["graph47_extra_trees"] = references[0]["graph47_extra_trees"]
    columns = [name for name in predictions if name not in {"fold", "features_outside_training_range"}]
    metrics = metric_table(predictions, cohort, columns)
    country_metrics, paired = paired_report(predictions, cohort, [
        ("quantity_ridge", "layout_ridge"), ("quantity_extra_trees", "layout_extra_trees"),
        ("selected_direct", "selected_full"), ("graph47_extra_trees", "selected_direct"),
        ("graph47_extra_trees", "selected_full"),
    ])
    show = cohort[["city", "country", TARGET, *COMPONENTS]].join(graph[[
        "covered_node_hull_area_km2", "sampled_in_reachability_mean",
    ]])
    predictions.join(show).to_csv(args.output / "experiment_1_predictions.csv")
    component_details.join(show).to_csv(args.output / "component_predictions.csv")
    inner.to_csv(args.output / "inner_folds.csv")
    write_json(args.output / "selected_settings.json", settings)
    write_json(args.output / "inner_scores.json", tuning)
    country_metrics.rename_axis("country").to_csv(args.output / "country_metrics.csv")
    paired.to_csv(args.output / "paired_gains.csv", index=False)
    metrics.to_csv(args.output / "experiment_1_metrics.csv", index=False)
    print(metrics[["model", "country_mae", "city_mae", "high_index_mae"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
