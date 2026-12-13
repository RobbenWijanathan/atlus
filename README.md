# Atlus: Road Networks and Commuting

Atlus studies which main-road network characteristics are associated with longer average commutes, and whether connectivity, geometry and accessibility add predictive information beyond basic network size. **Time Index (average one-way commute minutes)** is the primary target; **Traffic Index** is a reference. All predictors come from road graphs. Population and survey context support provenance/grouping only in this experiment.

## Follow-up experiments: audit, objectives, road attributes and small networks

Notebooks **05-08** investigate four predefined questions without assuming lower error. They preserve 01-04, every original input and every historical result. Time Index remains primary and Traffic Index remains a reference, regardless of which score looks better.

| Order | Notebook | Question |
| --- | --- | --- |
| 05 | [05_graph_data_audit.ipynb](notebook/05_graph_data_audit.ipynb) | Could measurement/coverage issues or unusual inputs help explain large errors? No predictor is fitted. |
| 06 | [06_robust_graph_regression.ipynb](notebook/06_robust_graph_regression.ipynb) | Compare squared/absolute-error ExtraTrees, absolute-error gradient boosting, Ridge, a fixed equal-weight Ridge/tree blend, and a median baseline on the original features. |
| 07 | [07_road_attribute_features.ipynb](notebook/07_road_attribute_features.ipynb) | Compare original versus observed-attribute enrichment with the original ExtraTrees and 32/16 MLP setups. |
| 08 | [08_small_neural_models.ipynb](notebook/08_small_neural_models.ipynb) | Report all six small neural presets, an inner-selected single model, a fixed three-seed ensemble, and a median baseline. |

Publish the new notebooks and `src/atlus/` files to the configured GitHub ref, upload the **complete unchanged `dataset/` folder** to `MyDrive/atlus/dataset`, then run 05, 06, 07 and 08 in fresh Colab runtimes. Each can prepare its own inputs. Reuse `requirements-graph-features.txt`; Colab's PyTorch/CUDA is preserved. CPU works and no new boosting library is required. `RUN_FULL=False` prepares inputs without predictive training; 05 is an audit even when `RUN_FULL=True`.

The same 342 cities/334 geographic groups and five outer folds are enforced. Feature preparation is shared under `dataset/outputs/followup_preparation/`, with strict per-city reuse of compatible original caches. Separate runs live under `graph_data_audit/`, `robust_graph_regression/`, `road_attribute_features/` and `small_neural_models/`, beneath `dataset/outputs/`. Outputs include source/input/package/configuration fingerprints, full comparison declarations, inner/stopping splits, every candidate history/selection, OOF predictions, metrics, paired differences, tail and named-city errors, negative-prediction counts, permutation importance, plots, interpretations and final models. Source/matching/old model files are unchanged.

Road attributes are conservative: reciprocal members must agree on a scalar observed lane count or speed; mph is converted to km/h, ambiguous tags stay missing. City means require at least 50% known physical-length coverage; a family is eligible when at least 70% of cities meet that rule. Every training fit additionally disables a family if its own training coverage fails the same rule, preventing held-out observations from activating unsupported inputs. Missing values are imputed only inside training. `known_lane_km` is a partial observed sum, not whole-network capacity; nominal speed is not measured travel speed. Coverage decisions and exact formulas are saved. Inadequate families are explicitly skipped; no data is fabricated and cities are never removed for poor prediction.

Both ExtraTrees objectives use the original six-configuration grid. Boosting has eight fixed configurations and random internal stopping disabled. All conventional tuning uses inner geographic CV. The six neural presets are fixed in `followup_models.py`; each receives outer predictions, including presets that lose inner selection. Only the group-disjoint stopping subset chooses configurations/epochs. The ensemble averages seeds 42/43/44 without seed selection. Final parameters/architectures use inner-selection modes and epochs use training-selected medians. No outer result selects features, weights, seeds or epochs.

Every notebook refreshes `dataset/outputs/followup_comparison/protocol_<id>/`. It includes **all completed compatible runs**, including 04 when its full artifacts are available. It checks exact cohorts, targets, graph hashes, groups, folds, settings, packages, report seals and individual task predictions; it never intersects changed cohorts or chooses a run by score. `run_compatibility.csv` lists missing/incomplete/incompatible sources; `all_model_comparisons.csv` retains the full matrix with descriptive ranks. The executed notebook alone is insufficient for this integrity-checked comparison: preserve 04's complete Drive run folder.

The audit records training-range flags, missingness/redundancy, geometry review evidence and graph examples for San Jose, Dhaka and Skopje. Range/negative-prediction associations are diagnostic hypotheses, not proof of bad data. No label, graph or feature is automatically changed based on audit outcomes. Paired reports state improvement, ties or worsening; fixed tail thresholds are diagnostic only. MAE skill and R² support cross-target comparison; native-unit MAE does not. Fold SD is descriptive, related targets are not independent replications, and choosing a winner from repeated internal experiments does not establish unbiased confirmation or causal road-edit effects.

Resume with unchanged inputs/source/settings/packages/device. Completed preparation, neural searches and individual model tasks are verified; interruptions restart the unfinished task. Changed automatic fingerprints create separate runs, and incompatible explicit IDs fail. Final models live at `<run>/final/<target>/<model>/`; the notebook performs a fresh-process reload. Graph-only inference returns the target name and units:

```python
from atlus.followup_models import predict_graph

result = predict_graph("new_city.graphml",
    "dataset/outputs/robust_graph_regression/<run_id>/final/time_index/et_absolute")
```

Inference requires a comparable directed EPSG:4326 city graph with positive observed edge lengths and matching saved source/packages, but no labels or demographic table. New code is split between `road_attributes.py`, `followup_models.py`, `followup_experiment.py`, `followup_audit.py` and `followup_reports.py`. With `PYTHONPATH=src`, run `python -m unittest discover -s tests -p test_followup_experiments.py -v`; tests use tiny synthetic graphs, with actual neural fitting/reload checks when a working PyTorch installation is available. Full city-level training is left to Colab.

## Experiment 04: road structure and commute time

Run [04_road_structure_commute_time.ipynb](notebook/04_road_structure_commute_time.ipynb), or [open it in Colab after publishing the source](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebook/04_road_structure_commute_time.ipynb). It works independently of notebooks 01-03, which retain their original Traffic Index approaches and historical results.

Both targets use all **342 cities / 334 geographic groups**, the same five outer geographic folds, seed 42 and 20% group-disjoint neural stopping splits. Targets are joined from `dataset/numbeo_traffic_index.csv` by stable city identity; existing Traffic Index values must agree with the prepared manifest. Source datasets, metadata and old results are never rewritten. Invalid graphs generate an exclusion report and stop the full-cohort comparison.

| Comparison, repeated for both targets | Predictors |
| --- | --- |
| Training-median baseline | No learned feature relationship; fitted once per target/fold |
| Ridge and ExtraTrees | Size only: node count, physical segment count, physical road length, covered-node hull area |
| Ridge and ExtraTrees | All 47 existing graph measurements |
| Small MLP | All 47 measurements; existing 32/16 architecture and training settings |

The full-versus-size ablation asks whether additional engineered features add predictive information beyond four size/coverage summaries. Covered-node area is a crop proxy, not official urban area. Existing small grids are selected by inner group CV. Every fit learns its own log-transform/imputation/scaling pipeline; MLP target scaling and stopping are training-only. Final parameter modes and median epochs come from inner selections, never outer scores.

**Run:** publish the updated source/notebook to the configured GitHub ref, copy this project's entire `dataset/` folder unchanged to `MyDrive/atlus/dataset`, open a fresh Colab runtime, and run all cells. CPU works; GPU is optional. Use `requirements-graph-features.txt` and preserve Colab's PyTorch/CUDA installation. No PyG dependency is needed. `RUN_FULL=False` prepares data without model training. Compatible raw-feature caches can be reused after hash/schema/code/package/sample/seed validation; historical caches are read-only.

Outputs live in `dataset/outputs/commute_structure/<run_id>/` (under `/content/drive/MyDrive/atlus/` on Colab). `preparation/` stores aligned targets, raw features, quality/audit reports, cache provenance and folds. Each `fold_N/` stores common inner/stopping assignments and separate target/feature-set/model artifacts. `reports/` contains city OOF predictions, fold/pooled MAE, RMSE and R², paired ablations, held-out importance, largest errors, graph case studies, plots and an interpretation generated from actual results. `final/<target>/<feature_set>/<model>/` stores fitted models and preprocessing with correct target names/units. `fresh_process_reload.json` records the notebook's tree/MLP reload checks.

MAE skill is `1 - model MAE / median-baseline MAE`, using matching validation cities. Positive values improve on the baseline; zero baseline MAE makes skill undefined. Compare targets using skill/R², not raw MAE with different units. Fold SD is descriptive, and these remain internal development estimates. Importance and ablations describe associations; correlated features, cropped main roads, label boundaries, uncertain dates, user-contributed Numbeo responses and missing travel demand limit interpretation. Editing a drawn graph does not establish the causal effect of building a road. No predictive improvement is assumed.

Resume unchanged inputs/source/settings/packages/device with `RESUME_RUN=True`; completed preparation and individual model tasks are integrity-checked. Changed automatic fingerprints create separate runs; incompatible explicit IDs fail. Interrupted tasks restart. Input-alignment errors are recorded as `input_validation_error.json` under the output root; graph failures and rejected old caches are recorded in preparation reports. Do not edit fingerprints to force reuse.

Offline inference, with matching source/packages and `src` on `PYTHONPATH`:

```python
from atlus.commute_models import predict_commute_from_graph

result = predict_commute_from_graph(
    "new_city.graphml",
    "dataset/outputs/commute_structure/<run_id>/final/time_index/full/extra_trees",
    "extra_trees",
)
print(result)  # target, name, units="minutes", prediction, model, feature_set
```

Use `final/traffic_index/...` for the reference target. Inference needs a comparable directed EPSG:4326 main-road graph with coordinates and positive observed edge lengths, plus saved artifacts; it requires no label or demographic CSV. Existing-city demonstrations are fitted-model checks, not generalization tests.

Implementation: `commute_experiment.py` handles target alignment, caching, nested evaluation and final fitting; `commute_models.py` adapts the existing preprocessing/save-load code; `commute_reports.py` produces metrics and diagnostics. Local checks: `python -m unittest discover -s tests -p test_commute_experiment.py -v` with `PYTHONPATH=src`. Tests use synthetic graphs; full city training is left to Colab.

## Data layout

The supplied `dataset/numbeo_traffic_index.csv` defines the authoritative **342-city** cohort. All 342 supplied traffic labels now have validated matching road graphs, and `processed/` has been rebuilt for this cohort. See [dataset collection instructions](dataset/README.md) for the resumable OSM scraper, commentable city queue, strict urban major-road scope, original-data backups, and coverage reports. `dataset/traffic_index.csv` always retains every supplied record, including explicit paths if a graph later goes missing; `dataset/reports/road_collection/summary.json` records current coverage. Historical experiment counts below describe the older cohort. Its original split assignments are preserved in `dataset/raw/legacy_splits.csv` and cannot be reused unchanged for 342 cities.

| Path | Purpose |
| --- | --- |
| `dataset/roads/` | Existing cropped, directed city road GraphML files |
| `dataset/traffic_index.csv` | All 342 supplied city labels, exact Traffic Index values, stable IDs, and relative graph paths |
| `dataset/raw/` | The three source CSVs, preserved byte-for-byte |
| `dataset/processed/city_manifest.csv` | One row per graph, with stable city ID, target, grouping and matching metadata |
| `dataset/processed/context_features.csv` | Explicit complete-case context cohort: city ID and two numeric predictors |
| `dataset/processed/ghs_urban.csv` | Cleaned GHSL urban-centre lookup, values and quality flags |
| `dataset/processed/worldcities.csv` | Cleaned location/administrative lookup, without population estimates |
| `dataset/processed/city_quality_of_life.csv` | Three economic covariates retained separately for possible later research |
| `dataset/processed/reports/` | Audit, column decisions, candidates, review cases, shared centres and split conflicts |

Road GraphML files, original source CSVs, target labels and prepared tables are tracked in Git alongside the source code. Model artifacts, caches, generated outputs and temporary environments remain ignored, including everything in `dataset/outputs/`. Colab reads the same dataset structure from Drive at `/content/drive/MyDrive/atlus/dataset`.

## Rerun all three experiments on 342 cities

Use the [notebook guide](notebook/README.md) and run **01 → 02 → 03** in fresh Colab runtimes after publishing the updated notebooks and source to GitHub. Copy this project's complete `dataset/` folder to `MyDrive/atlus/dataset`; the default Drive paths are unchanged. Preparation already describes the expanded cohort.

All notebooks require **342 labeled cities (334 geographic groups)** and verify identical five-fold geographic assignments, seed 42 and a 20% group-disjoint neural stopping split. Shared manifests/outer folds/inner assignments are recorded in `dataset/outputs/comparison/`. Every labeled city must survive validation before training. Missing population/context and undefined numeric graph statistics do not remove cities; imputation, scaling, tuning and ordinal cutpoints stay inside training partitions.

Original models, features, tuning grids and scoring rules are retained. Optional previous-run settings now default to `"auto"`: discover the newest run matching the complete cohort, targets, graph hashes, groups, folds and split settings, never the best score. Old-cohort runs are skipped. Pin an exact compatible path for repeat comparisons. No old predictions are reduced to a city intersection.

Older notebook outputs have been cleared. New runs regenerate all metrics, diagnostics and interpretations; no 342-city performance is claimed before execution. Changed data/source fingerprints create separate run directories without overwriting old results. Regression MAE/RMSE and class-rank MAE have different units; cross-approach category comparisons bin compatible continuous OOF predictions using the classifier's training-only cutpoints. These remain internal development estimates, not an untouched test set.

## Prepare or refresh the tables

From the repository root in PowerShell:

```powershell
conda activate atlus-graphs
$env:PYTHONPATH = "src"
python -m atlus.prepare_data --dataset-root dataset
```

If dependencies are missing, install `requirements-graphs.txt` in that environment. Use Python 3.12 or newer. The CSV workflow itself uses pandas and NumPy; OSMnx and NetworkX support the graph utilities/viewer.

On the first run, the three imported CSVs move from `dataset/` to `dataset/raw/` without changing their contents. New tables are written to `dataset/processed/`. The original targets and road graphs are never rewritten by this preparation command.

Unchanged inputs reuse verified outputs. Changed raw files, matching configuration, preparation code or edited output files produce a clear stale-artifact error. Code/config fingerprints allow Windows/Linux line-ending differences; raw datasets are checked byte-for-byte. After reviewing a deliberate change, regenerate the derived tables with:

```powershell
python -m atlus.prepare_data --dataset-root dataset --rebuild
```

This replaces only generated `processed/` files after the new build succeeds. Put updated source CSVs directly in `raw/`; two different copies of the same source filename are rejected. Do not change a matching fingerprint just to make an old geographic match pass: a different GHSL release needs a new geographic review.

To audit compatibility with the saved historical splits as well:

```powershell
python -m atlus.prepare_data --dataset-root dataset --rebuild --legacy-splits outputs/archive/local_validation/20261202T144306Z_d1777d25/splits.csv
```

## Feature decisions and leakage

| Data | Decision |
| --- | --- |
| GHSL urban-centre population, 2025 | Optional predictor `population`, in **people**; preserve fractional estimates |
| GHSL area, 2025 | Keep **km2** as the denominator and audit metadata |
| Population divided by GHSL area | Optional predictor `population_density_people_per_km2`, in **people/km2** |
| GHSL road density | Absent from this CSV; no value is invented or substituted |
| Worldcities names, country, administrative region, coordinates and IDs | Matching metadata only |
| Worldcities population | Excluded: estimates can refer to urban or municipal populations and have different/unknown dates |
| Quality of Life Index, Traffic Commute Time Index and Rank | Excluded from predictors; the composite includes commute information |
| Purchasing power, cost of living, property-price/income ratio | Cleaned as isolated research covariates; **not** in the default feature allowlist |
| Safety, healthcare, pollution, climate, country income groups and capital status | Outside the initial road-graph/context comparison |

The feature helper permits only the two GHSL context predictors. It rejects targets, rankings, city IDs, coordinates, matching fields and survey columns. Never turn the entire manifest into predictors with `select_dtypes`: it contains the target and matching metadata. Missing values stay missing; no global imputation or learned scaling is performed. Apply `log1p` in the pipeline and fit scaling or imputation inside training folds.

The quality-of-life formula can legitimately produce zero, so zero is not automatically treated as missing. Namibia's ISO code `NA` is also preserved; use `keep_default_na=False` when reading the cleaned worldcities lookup directly. These decisions and the source columns/units are recorded in the audit and feature schema.

## City matching and evaluation

City IDs retain country and supplied administrative region, including Cluj-Napoca, London (UK), Vancouver (Canada), and San Jose (California). Worldcities matching checks country, exact or reviewed names, supplied regions and map location; ambiguous candidates are never resolved by row order or automatic fuzzy matching. Administrative points outside the crop are flagged, including Anchorage's municipality point.

`configs/metadata_matches.csv` records the previous **sealed geographic GHSL audit** and its source fingerprints. The supplied GHSL file exactly matches that audit's general-characteristics source. Existing matches are retained only if that source fingerprint, country, evidence and verification point are compatible with the current graph. The new CSV contains no polygons, so other name/country candidates stay pending review rather than becoming approved population matches.

GHSL values describe **urban-centre context**, which can cover several named cities; they are not measurements inside the roughly 20 km by 20 km road crop. GHSL's reference year is 2025. The exact traffic, quality-of-life and worldcities source editions are unverified, so temporal alignment remains a limitation.

Cities sharing a reviewed GHSL centre or an existing metropolitan group are grouped transitively. Saved partitions/folds are checked when supplied, never moved or recreated. This command does not train models, inspect test performance or select features using target correlations. The historical test set was already inspected; future comparisons should use development-only group CV, and stronger confirmation needs genuinely new cities or a separately justified design.

Compare graph-only, numeric-only and graph-plus-context models on the **same explicitly selected context cohort and folds**. Do not attribute a change from the full graph cohort to adding context alone. No improvement has been established by this data-preparation work.

## Use the prepared data

With `src` on `PYTHONPATH`:

```python
from pathlib import Path
import osmnx as ox
from atlus.prepare_data import load_prepared_dataset, context_feature_matrix

root = Path("dataset")
manifest = load_prepared_dataset(root)  # verifies source/output fingerprints
y = manifest["traffic_index"].to_numpy()
groups = manifest["split_group"].to_numpy()
first_graph = ox.load_graphml(root / manifest.iloc[0]["graph_path"])

# Optional context experiment: explicitly use this cohort for every comparison.
cohort = manifest.loc[manifest["context_eligible"]].copy()
X_context = context_feature_matrix(cohort)  # indexed in the same city order
y_context = cohort["traffic_index"].to_numpy()
```

In Colab, set `root = Path("/content/drive/MyDrive/atlus/dataset")` after mounting Drive and importing the GitHub source. The prepared metadata supports alignment/grouping; the GNN experiment below uses graph features only.

## Local viewer and checks

```powershell
python import_graph_visualize_test/view_graph.py
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p test_prepare_data.py -v
python -m unittest discover -s tests -p test_graph_dataset.py -v
```

The viewer opens Jakarta and has an **Open GraphML** button, pan/zoom controls and image export. Reusable road normalization/cropping stays in `src/atlus/graph_cleaning.py`; all current tabular preparation lives in `src/atlus/prepare_data.py`.

Earlier image/CNN approaches have been removed. Historical local audit/split records remain in ignored `outputs/archive/` for reference. The archived splits come from an earlier experiment and are not a fresh test set.

## Train the graph-only model in Colab

[Open the graph notebook in Colab](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebook/01_graph_traffic_index.ipynb)

Publish the new source files and dataset to your GitHub repository. Review `git diff` and `git status`, then commit and push to the branch configured by `REPO_REF`. The link works after those files exist on `main`. Copy `roads/`, `traffic_index.csv`, `raw/`, and `processed/` to `MyDrive/atlus/dataset` for Colab; skip generated `outputs/` and temporary environments.

Open the notebook, select a GPU runtime if available, edit its settings cell, and run all cells in order. It verifies the GitHub checkout, preserves Colab's PyTorch installation, mounts Drive, checks a tiny synthetic GNN batch, validates/caches each city, and runs evaluation. CPU is supported. `RUN_FULL=False` prepares and inspects the cohort without training. No pretrained model is downloaded.

All experiment outputs persist in **`MyDrive/atlus/dataset/outputs/graph_gnn/<run_id>/`**, including graph caches, input/source fingerprints, package versions, exclusion reports, common cohort/folds, inner stopping splits, fold checkpoints and histories, predictions, plots, metrics, baseline estimators, and final models. Source graphs and target values are read-only.

The GNN has two GraphSAGE layers with 32 hidden units, mean/max graph pooling, graph-size features, dropout 0.2 and a small regression head. Inputs are in/out degrees, incoming/outgoing mean lengths (metres), no-edge flags and incoming road-class counts. Link classes merge with their parent; missing class is `unknown`. Invalid lengths cause reported exclusions. Directed edges, parallel roads and loops remain; messages travel along existing source-to-target edges. Lengths influence node summaries rather than a separate edge encoder. Coordinates validate the graph but never enter the model. No city/demographic/survey fields are inputs.

Graph-statistics Ridge (fixed alpha 100) uses counts, directed length/degree summaries and road fractions; mean and median use training targets only. Every model uses the same eligible cities and outer geographic folds. Graph features receive `log1p`, then training-only scaling. Node normalization weights training nodes equally, while target/graph normalization and loss weight cities equally.

Evaluation is **internal group CV**, generally five folds, including cities from the earlier inspected test set. Each outer training fold has a group-disjoint inner stopping split; only that inner split chooses the GNN's epoch count. The GNN is then refitted on the entire outer training fold for that count. Other settings are fixed, with no model/seed search. Historical assignments are audited when available; the current CV protocol is explicitly new and does not reuse those assignments as an untouched test. No improvement is assumed.

Read `model_comparison.csv`, `fold_metrics.csv`, `paired_fold_mae.csv` and the OOF diagnostic plots. MAE/RMSE are in original Traffic Index units; R² may be negative. Residual is always actual minus predicted. Fold SD is descriptive, not a significance test on independent samples. If Ridge matches/beats the GNN, learned topology has not shown additional predictive value over these summaries. Crop/label boundary differences, collection dates, the small city sample, and reused cities limit conclusions; new cities are needed for stronger confirmation.

The final model is fitted on all retained cities using the median inner-selected epoch count. Its training fit is not independent evaluation. With `src` on `PYTHONPATH`:

```python
from atlus.graph_model import predict_traffic_index_from_graph

prediction = predict_traffic_index_from_graph(
    "dataset/roads/jakarta__indonesia.graphml",
    "dataset/outputs/graph_gnn/<run_id>/final/gnn",
)
print(prediction)  # Original Traffic Index units; existing-city demonstration.
```

For a new city, supply a comparable main-road EPSG:4326 directed GraphML with x/y node coordinates and finite positive edge lengths in metres. It needs no city identity, labels, GHSL, population or online lookup. Keep the matching Git source revision and load `final/gnn` to predict without retraining; the notebook checks this in a fresh Python process. A model cannot infer unobserved traffic conditions from road structure alone.

Resume with unchanged settings/data/source and `RESUME_RUN=True`. The automatic run ID derives from the configuration; an explicit mismatched `RUN_ID` is rejected. A completed fold is checksum-verified and reused. An interrupted fold restarts; epochs inside that fold are not resumed. Use `RESUME_RUN=False` and `RUN_ID=None` for a fresh directory. Never edit fingerprints to bypass a stale-artifact error.

Common fixes:

- **Stale prepared data:** review changes, run `python -m atlus.prepare_data --dataset-root dataset --rebuild`, and copy refreshed data to Drive. The experiment does not silently rebuild matching metadata.
- **GitHub notebook/source missing:** commit/push the source and choose the published `REPO_REF`.
- **Existing clone has another ref/local changes:** save your work and explicitly choose the correct checkout; the notebook does not reset it.
- **CUDA out of memory:** reduce `BATCH_SIZE` to 1 and start a new run; do not silently drop larger cities.
- **Missing torch locally:** install a PyTorch build appropriate for your CPU/GPU first. Colab already supplies it. Then install `requirements-gnn.txt`.
- **Invalid graph/lengths:** inspect `exclusions.csv`; resolve the underlying source issue explicitly. Missing is not zero.

Local execution uses the same source:

```powershell
python -m pip install -r requirements-gnn.txt
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Then run the notebook locally from the repository root with `DATASET_ROOT="dataset"` and `OUTPUT_ROOT="dataset/outputs/graph_gnn"`, or call `start_experiment` and `run_experiment` from `atlus.graph_experiment`. The tests use tiny synthetic graphs; local checks do not establish city-level performance.

## Engineered graph features and a small MLP

[Open experiment 02 in Colab](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebook/02_graph_features_traffic_index.ipynb)

This second notebook converts each main-road GraphML into **47 predefined graph statistics**, then compares mean/median, tuned Ridge, tuned ExtraTrees and a small feedforward MLP. It is graph-feature regression. The GNN approach is unchanged; previous run directories remain available, while notebook outputs are cleared for rerunning.

Source is in `graph_statistics.py`, `feature_models.py`, and `feature_experiment.py` under `src/atlus/`. The feature dictionary includes formulas, units, representations, transforms, missing rules and approximation definitions; it is saved with every run. Only the declared feature columns enter any estimator. City IDs, absolute coordinates, survey/demographic fields and grouping metadata do not enter X.

| Feature family | Measurements |
| --- | --- |
| Size/density | Nodes, operational junctions, physical segments/length, covered-node hull area and densities |
| Connectivity | Physical degree, dead ends, junction proportions, weak/strong components, topology bridges |
| Geometry | Segment lengths, nearest-junction spacing, circuity, orientation entropy |
| Accessibility | Seeded length-weighted incoming closeness/harmonic accessibility, reachability, reachable path distances and betweenness |
| Local structure/hierarchy | Triangle clustering, transitivity, cycle rank, road-class length shares and known one-way tags |

Geographic spacing uses projected metres; accessibility uses distances along directed roads. Existing conservative reciprocal pairing avoids counting a two-way road twice while preserving distinct parallel roads. The routing graph takes the minimum-length parallel arc for an ordered pair. Triangle/cycle metrics use a simple undirected copy without loops. Junctions mean existing nodes with physical degree >=3, without junction consolidation; grade-separated crossings are never joined. Hull area is a covered-node proxy, not official urban area. Crop boundaries can create artificial dead ends, and main-road measurements do not describe the complete city network.

Centrality uses up to 128 reproducibly sampled source nodes per city. Sample IDs, seed and package versions are recorded. Closeness/harmonic measurements are incoming landmark estimates; unreachable pairs contribute zero accessibility, while path-distance summaries use reachable pairs and report reachability separately. No full all-pairs matrix is saved. Conventional clustering counts triangles, so rectangular grids can have low values. These statistics are structural proxies, not direct traffic demand/capacity measurements.

Undefined measurements stay missing. Each training fit learns medians and scaling, after explicit `log1p` transforms for selected count/distance/ratio columns. There are 47 fixed missing indicators; the transformed width is 94. A column missing throughout training is disabled, including its indicator, while retaining that width. This prevents a newly observed inference value from activating untrained neural weights. No global imputation, scaling or target-based feature selection occurs.

The MLP has hidden layers of 32 and 16 units, ReLU, dropout 0.1, L1 regression loss, and Adam with learning rate 0.001/weight decay 0.001. Target standardization is training-only. Its inner geographic stopping split selects epochs; the model and preprocessing are then refitted on all outer training cities. Ridge alpha and ExtraTrees depth/leaf size are selected with inner group CV that includes preprocessing. The small grids are fixed in source. Final fitted-all models use the mode of inner-selected conventional parameters and median inner-selected MLP epochs; their demonstrations are not independent evaluation.

To run:

1. Publish the new notebook, three modules, `requirements-graph-features.txt`, tests and README to the configured GitHub branch manually. Review changes, then commit and push; no training artifacts belong in that commit.
2. Copy the complete prepared dataset to `MyDrive/atlus/dataset`. Run notebook 01 on the expanded cohort first if you want its matching GNN predictions included; automatic discovery reads its Drive `dataset/outputs/graph_gnn/<run_id>/` directory.
3. Open the Colab link above and review the first settings cell. CPU is supported; GPU is optional. The install cell preserves Colab's torch/CUDA and does not require PyTorch Geometric.
4. Run cells in order. `RUN_FULL=False` validates/extracts features without fitting models. Extraction is cached one city at a time, with progress messages.
5. Read `model_comparison.csv`, paired fold differences, high/low-target bias, errors, and diagnostic plots. All generated files persist in **`MyDrive/atlus/dataset/outputs/graph_features/<run_id>/`**.

Previous GNN input manifests/folds must match all city IDs, graph hashes, targets, geographic groups and split settings. Its saved OOF predictions enter comparison only for the same full training/evaluation cohort and folds. With `PREVIOUS_GNN_RUN="auto"`, incompatible old cohorts are skipped; an explicitly supplied incompatible path raises an error. Missing artifacts use the same deterministic full-cohort folds without a GNN comparison. Set `PREVIOUS_GNN_RUN=None` to disable optional reuse. Historical notebook scores are never hardcoded into current results.

These are iterative internal development estimates on previously inspected cities. Fold SD is descriptive, not a significance test. Exploratory tree permutation importance is computed on each outer validation fold but is not used to select features; correlated columns can obscure importance and no causal claim follows. Keep extreme/high-traffic cities even if prediction is poor. Report honestly whether the MLP beats conventional models; independent confirmation requires new cities or a separately justified design.

Graph-only inference, after installing dependencies and putting `src` on `PYTHONPATH`:

```python
from atlus.feature_models import predict_traffic_index_from_graph_features

value = predict_traffic_index_from_graph_features(
    "dataset/roads/jakarta__indonesia.graphml",
    "dataset/outputs/graph_features/<run_id>/final",
    model_name="mlp",  # Also ridge, extra_trees, mean, median.
)
```

Use a new compatible GraphML for an unseen city. Inference extracts the saved schema and uses the saved preprocessing/model; no label CSV, demographic table, city identity or online lookup is required. The notebook verifies the MLP prediction in a fresh Python process. Keep the matching source revision and the recorded extraction/scikit-learn package versions for reproducible reloads.

For local use, install a suitable PyTorch build first, then `python -m pip install -r requirements-graph-features.txt`. Run the notebook from the repository root with local dataset/output paths, or call `start_feature_experiment` and `run_feature_experiment` from `atlus.feature_experiment`. Run `python -m unittest discover -s tests -v` with `src` on `PYTHONPATH`; tests use tiny synthetic graphs, not expensive city training.

Resume with the same settings, source and data using `RESUME_RUN=True`. Completed cities/folds are verified; interrupted folds restart. Changed settings get a new automatic ID. For a fresh run, set `RESUME_RUN=False` and `RUN_ID=None`. Do not edit fingerprints to bypass mismatches. Common fixes:

- **Stale prepared data:** review the change and explicitly rebuild preparation as documented above, then copy refreshed data to Drive.
- **Old run incompatible:** inspect the mismatch, restore its correct input files, or explicitly start a new protocol with `PREVIOUS_GNN_RUN=None`.
- **Feature extraction is slow:** preserve the partial run and resume; centrality is more expensive than the MLP. Reducing sample count creates a different experiment/run.
- **Undefined feature:** inspect feature quality/audit reports; missing statistics are handled inside training, without arbitrary city removal.
- **Missing source/ref or dirty clone:** publish the files/select the correct checkout after saving work; the notebook does not reset it.
- **Reload version error:** restore versions recorded in `packages.json` and the model JSON rather than bypassing the check.

Source definitions: [GHSL UCDB R2024A](https://human-settlement.emergency.copernicus.eu/ghs_ucdb_2024.php), [Numbeo quality-of-life methodology](https://www.numbeo.com/quality-of-life/indices_explained.jsp), [Simplemaps worldcities fields](https://simplemaps.com/data/world-cities). Graph measurement references: [NetworkX centrality](https://networkx.org/documentation/stable/reference/algorithms/centrality.html), [NetworkX clustering](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.cluster.clustering.html), [OSMnx reference](https://osmnx.readthedocs.io/en/stable/user-reference.html).

## Five relative Traffic Index levels (experiment 03)

[Open experiment 03 in Colab](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebook/03_graph_ordinal_traffic_index.ipynb)

This experiment asks whether main-road structure distinguishes cities with relatively lower/higher Traffic Index, and whether an ordinal MLP beats conventional classification and discretized regression. These are **experimental relative Traffic Index levels**, not official congestion categories. The source index is composite. Classification does not repair a weak graph/target relationship or create new information. Real classifier comparisons require executing this notebook; implementation and synthetic checks alone establish no predictive improvement.

| ID | Relative level |
| --- | --- |
| 0 | Very low |
| 1 | Low |
| 2 | Moderate |
| 3 | High |
| 4 | Very high |

The source is `traffic_index.csv` (`City`, `Traffic Index`, `graph_file`), aligned to `processed/city_manifest.csv` by stable city ID. The recorded historical run used **203 cities, 195 geographic groups and 47 graph features**. Previous run directories remain available, while notebook outputs have been cleared. The current prepared data covers 342 cities and 334 groups; the original target table is backed up in `raw/legacy_traffic_index.csv`. All three notebooks validate the complete new cohort at runtime.

`src/atlus/ordinal_models.py` implements cutpoints, probability checks, both neural heads, metrics and offline inference. `ordinal_experiment.py` reuses existing extraction/preprocessing/fold/seal helpers. This is **graph-feature ordinal classification**, not a GNN. Only the 47 explicit graph columns enter predictors. Absolute coordinates, city/country/IDs/groups, population/GHSL values, survey indices, ranks, targets and class labels cannot enter X. Coordinates support graph measurement/validation only. No target-driven feature expansion is performed.

The existing measurements retain directed-arc, physical-road and simple-topology distinctions. Genuine parallel roads remain; geometric crossings create no junctions. Spacing measures spatial proximity, while shortest paths measure accessibility along roads. Centrality is a structural proxy, not observed traffic volume; rectangular grids can have low triangle clustering. Covered-node hull area is not official urban area. Approximate city-centre crops, unequal coverage, crop-boundary dead ends, divided-road/intersection representation, city-label versus graph-footprint mismatch, unknown collection dates, unobserved demand and public transport limit interpretation. City-level labels do not validate road-level congestion maps.

### Labels and geographic evaluation

Cutpoints are the training partition's 20th/40th/60th/80th percentiles using `numpy.quantile(method="linear")`. Intervals are `(-inf,c0]`, `(c0,c1]`, `(c1,c2]`, `(c2,c3]`, `(c3,+inf)`. Values exactly on a cutpoint belong to the lower class; equal targets are never split. Duplicate cutpoints or a missing training class cause a clear failure; there is no jitter, class dropping or automatic fallback. The descriptive full-cohort equal-width/quantile count table never selects settings.

Inner conventional selection derives cutpoints from inner-fit cities only. Neural stopping derives them from its fit subset only. Outer refits derive them from all outer training cities; the outer validation fold selects nothing. Final deployment cutpoints come from the complete retained development cohort and are frozen. All sets and their training city IDs are saved. Classes describe relative positions in each training distribution, so their absolute index boundaries differ across folds; pooled OOF metrics combine these fold-relative labels.

Five group-disjoint outer folds are used where supported, preserving metropolitan/shared-centre groups. Exact compatible experiment 02 folds are preferred, then compatible GNN folds; otherwise a documented deterministic GroupKFold protocol is created. Changed cohorts are never silently restricted to old predictions. Every outer, conventional inner and neural stopping split checks geographic isolation. These are internal model-development estimates on previously inspected cities, not a fresh untouched test set.

Models share one eligible cohort and folds: training-majority, training-median class (lower integer on a median tie), logistic regression, ExtraTrees, softmax MLP and rank-consistent ordinal MLP. Small fixed conventional grids use group-aware inner validation with training-only labels/preprocessing. Selection maximizes mean macro-F1, then minimizes class-rank MAE, then uses deterministic parameter order. Both MLPs use 32/16 ReLU hidden units, dropout 0.1 and Adam (lr 0.001, weight decay 0.001). Softmax uses five logits and cross entropy. Ordinal uses one shared score minus four ordered learned thresholds (positive softplus gaps), with cumulative binary cross entropy. These **learned neural score thresholds are distinct from Traffic Index cutpoints**. Monotonic cumulative probabilities yield five nonnegative class probabilities by adjacent differences; primary prediction is argmax for both MLPs, with lower-class ties.

Both neural models share each outer fold's group-disjoint stopping split. Fit-only preprocessing/cutpoints select epochs by stopping macro-F1, then lower class-rank MAE, then fewer epochs. A newly initialized model and new preprocessing are fitted on all outer training cities for that epoch count. Labels are never standardized. The reused preprocessing applies documented log transforms, training medians, fixed missing indicators and training scaling, with stable handling of entirely missing columns.

Compatible previous Ridge/ExtraTrees/MLP regression and GNN OOF predictions are binned with exactly the classifier's outer-training cutpoints. Matching city IDs, exact targets/graph hashes/groups/folds, run manifests, completed fold seals and saved predictions are required. Missing/incompatible runs remain historical context, with evidence recorded. A fixed Ridge(alpha=100) is also refitted on the current folds and binned, ensuring a modest regression comparator without manufacturing old predictions. Binned regression has no class probabilities; probability cells are blank with a reason.

Macro-F1 is primary, averaging fixed labels 0..4 with zero contributions for undefined class F1. Accuracy, balanced accuracy, class-rank MAE, quadratic weighted kappa, within-one-class accuracy and per-class precision/recall/F1/support are saved. Undefined per-class values, balanced accuracy when a true class is absent, and undefined kappa are null with reasons in JSON (blank in CSV). Fold summaries include defined-score counts, means/SD, pooled OOF scores and paired fold differences. Class-rank MAE is not Traffic Index MAE. Fold SD is descriptive; no independent-sample significance claim or probability calibration claim is made. Actual results generate an interpretation that states when the ordinal MLP loses to a conventional or binned-regression model.

### Publish and run manually

1. Review `git status` and `git diff`, then publish the updated notebooks, source, configuration and requirements to the branch selected by `REPO_REF` (default `main`). Keep the same revision across the three runs.
2. Copy the complete prepared input dataset to `/content/drive/MyDrive/atlus/dataset`. Run notebooks 01 and 02 first to include their matching 342-city predictions and feature caches. Automatic discovery reads their complete `outputs/graph_gnn/<run_id>/` and `outputs/graph_features/<run_id>/` directories. Older-cohort results are skipped; partial exports are insufficient for direct comparison.
3. Open the Colab link, optionally select GPU, review the settings near the top and run cells in order: runtime/source/dependencies, Drive validation, cohort/cache audit, label explanation, outer evaluation, diagnostics, final models, inference/reload. CPU is supported. Existing Colab torch/CUDA is preserved; install only `requirements-graph-features.txt`. PyTorch Geometric is not required.
4. `SEED=42`, `CV_FOLDS=5`, five quantile classes, `BATCH_SIZE=16`, `MAX_EPOCHS=300`, `PATIENCE=30`, and `CENTRALITY_SAMPLES=128` are the defaults. `RUN_FULL=False` performs preparation only. The checkout lives at `/content/atlus`; wrong remotes/refs or local changes cause a clear error without reset/deletion.

Every generated experiment artifact goes under **`/content/drive/MyDrive/atlus/dataset/outputs/graph_ordinal/<run_id>/`**, locally **`dataset/outputs/graph_ordinal/<run_id>/`**. Source datasets stay trackable and generated outputs remain ignored. `run.json` locks settings, source commit/dirty status, code fingerprints, packages, input hashes and prior references. `preparation/` contains audit/exclusions, feature schema/order/quality, raw features, graph audits, cache provenance, prepared provenance, common manifest/folds and old-result compatibility. Each `fold_N/` contains inner/stopping assignments, every cutpoint set, class counts, selections, model artifacts, histories and OOF rows. `reports/` contains fold/pooled/per-class metrics, comparisons, paired differences, cutpoint/class distributions, ordered raw/normalized confusion matrices, recall, rank/error plots, extreme-level errors, largest errors and predicted frequencies. `final/` contains all six deployment classifiers, frozen label cutpoints, mode/median selections and save/reload checks. The notebook also checks a fresh Python process.

Resume unchanged source/data/settings/packages/prior references with `RESUME_RUN=True`. Completed preparation/folds/reports/final models are checksum-verified; interrupted phases restart, rather than resuming individual epochs. Changed automatic fingerprints select a separate directory. A mismatched explicit `RUN_ID`, stale cache or modified completed artifact fails. For a fresh run set `RESUME_RUN=False`, `RUN_ID=None`. Never edit fingerprints to force compatibility. Old feature caches are reused only after per-city schema/code/package/graph/hash/sample/seed checks; rejected old caches are reported and extracted afresh inside the new run.

### Offline graph-only category inference

Final models use the deterministic mode of inner-selected conventional parameters and median selected neural epochs (rounded down, minimum one). Keep the recorded source/package versions and complete `final/` folder. Only load trusted estimator artifacts.

```python
from atlus.ordinal_models import predict_traffic_level_from_graph_features

model_dir = "dataset/outputs/graph_ordinal/<run_id>/final"
# Existing-city fitted-model demonstration, not independent evaluation.
result = predict_traffic_level_from_graph_features(
    "dataset/roads/jakarta__indonesia.graphml", model_dir, "ordinal_mlp")
print(result)  # class_id/name, ordered five probabilities/names, frozen label cutpoints

# New comparable main-road GraphML, offline after dependencies/artifacts are available:
result = predict_traffic_level_from_graph_features("new_city.graphml", model_dir)
```

Inference loads one compatible directed EPSG:4326 graph with x/y node coordinates and finite positive lengths in metres, extracts the saved features and applies fitted preprocessing. It requires no traffic CSV, identity, demographics or online lookup. It predicts a relative category, not an exact numeric Traffic Index; the existing regression APIs remain available separately. A fresh-process example, with `src` on `PYTHONPATH`:

```powershell
python -c "from atlus.ordinal_models import predict_traffic_level_from_graph_features as p; print(p('new_city.graphml', 'dataset/outputs/graph_ordinal/<run_id>/final'))"
```

For local notebook execution, use the repository root, `DATASET_ROOT="dataset"`, `OUTPUT_ROOT="dataset/outputs/graph_ordinal"`, and set previous paths to the local runs. Install a suitable PyTorch build first and `python -m pip install -r requirements-graph-features.txt`. Alternatively call `start_ordinal_experiment` and `run_ordinal_experiment` from `atlus.ordinal_experiment`. Run synthetic checks with `$env:PYTHONPATH="src"; python -m unittest discover -s tests -p test_ordinal_experiment.py -v`. Full city training is intentionally left for the actual experiment.

Common fixes:

- **Missing source/ref:** manually publish the new files and select the correct branch/tag; the Colab link works after publication.
- **Missing input:** copy `traffic_index.csv`, `roads/`, `raw/`, and the complete `processed/` directory, including provenance.
- **Stale prepared provenance:** review changes, explicitly rebuild preparation using the earlier command, and copy refreshed data to Drive. Do not edit its fingerprints.
- **Incompatible old features/results:** inspect `preparation/cache_provenance.json` and `previous_comparisons.json`. Restore complete original runs for controlled reuse. Invalid old features are re-extracted; mismatched OOF rows remain historical only.
- **Stale current run/model or reload package mismatch:** restore recorded inputs/source/versions or start a fresh directory. Do not overwrite a completed incompatible run.
- **Missing dependencies:** install the feature requirements; install a suitable torch build locally, preserving Colab's existing matched torch/CUDA.
- **Insufficient groups/classes or duplicate quantiles:** inspect the saved city/split/cutpoint records and review the data explicitly. The experiment does not retry seeds or quietly alter the five-class task.
