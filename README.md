# Atlus: Road Networks and Commuting

Atlus studies whether city main-road structure predicts average one-way commute time, and whether connectivity, geometry and accessibility add information beyond network size. **Time Index, in minutes, is the primary target; Traffic Index is a reference.** Every predictor comes from the road graphs. This is an undergraduate Deep Learning + GIS study of associations.

## Current findings

The checked-in notebooks contain completed runs on **342 cities and 334 geographic groups**. Results below were reviewed on **13 December 2026**. Tables use pooled out-of-fold (OOF) scores, rounded as displayed in the executed notebooks. Fold mean/SD and every predefined comparison remain in their saved outputs. Full Drive model/prediction folders have not been copied into this checkout, so this review does not independently revalidate their seals or reconstruct undisplayed predictions.

- Road structure provides useful but limited predictive information. ExtraTrees achieves about **6 minutes MAE**, improving on the matching training-median baseline by **11-13%**.
- In experiment 04, the full 47 features reduce commute MAE from **6.462 to 6.041 minutes**, beating size-only ExtraTrees in **5/5 folds**. This is the clearest evidence that structure adds information beyond size.
- In experiment 06, the original squared-error ExtraTrees remains best overall. Absolute-error trees, boosting and the fixed blend do not improve its pooled MAE.
- Smaller MLPs make modest gains over the original MLP, but no neural approach beats the compatible ExtraTrees reference. The best observed fixed commute MLP saves only **0.043 minutes**, about **2.6 seconds**, versus the reference MLP.
- Lane and speed enrichment was **not evaluated**: both attribute families failed the predefined availability threshold. A skipped experiment does not establish that those attributes are useless.
- Long commutes remain systematically underestimated. A six-minute overall MAE does not mean every city is predicted within six minutes.

### Keep the two comparison groups separate

The Colab environments produced different package fingerprints **and different city-to-fold assignments**, despite equal cohort sizes and the same seed setting. For example, Dhaka is in fold 0 in 04/08 and fold 2 in 06/07; Skopje moves from fold 1 to fold 3. The current code regenerates `GroupKFold` assignments using installed packages; seed 42 alone does not freeze a fold manifest across environments.

| Comparison group | Completed notebooks | Recorded shared protocol | Compatible comparisons |
| --- | --- | --- | --- |
| A | 03, 04, 08 | `protocol_a2181ea0d0ef` | The 04/08 regression reports accept each other; 03 has a separate classification task |
| B | 01, 02, 05, 06, 07 | `protocol_2d04a167700f` | The latest 07 report accepts 06/07; 02 also verifies its previous GNN comparator |

The newer **5.937** versus older **6.041** commute MAE is descriptive, not a controlled improvement. They use different folds/environments and matching baselines. Do not merge the two groups into one claimed winner. A formal cross-run comparison needs a single recorded environment and frozen city/fold assignments before rerunning; the existing compatibility checks should remain strict. Package differences coincided with these split changes; the responsible package/version cannot be identified from the displayed notebook outputs alone.

### 04: structure beyond size — group A

| Model | Time MAE (min) | Time R2 | Traffic MAE | Traffic R2 |
| --- | ---: | ---: | ---: | ---: |
| Training median | 6.816 | -0.003 | 38.281 | -0.025 |
| ExtraTrees: size only | 6.462 | 0.115 | 35.500 | 0.121 |
| ExtraTrees: full 47 | 6.041 | 0.227 | 33.816 | 0.227 |
| Ridge: size only | 6.290 | 0.156 | 35.359 | 0.169 |
| Ridge: full 47 | 6.118 | 0.192 | 34.495 | 0.201 |
| MLP: full 47 | 6.339 | 0.149 | 35.012 | 0.149 |

Full versus size-only ExtraTrees improves mean fold commute MAE by **about 0.42 minutes**, with lower error in 5/5 folds; Traffic Index improves in 4/5 folds. The full-feature tree has 11.4% commute MAE skill and 11.7% Traffic Index skill versus its matching median baseline. Correlated features limit interpretation of individual importance values. These results support an association with network structure, not a causal effect of changing roads.

### 06: robust regression objectives — group B

| Model | Time MAE (min) | Time R2 | Traffic MAE | Traffic R2 |
| --- | ---: | ---: | ---: | ---: |
| Training median | 6.819 | -0.002 | 38.323 | -0.025 |
| ExtraTrees: squared error | 5.937 | 0.267 | 33.136 | 0.267 |
| ExtraTrees: absolute error | 6.006 | 0.256 | 33.322 | 0.247 |
| Gradient boosting: absolute error | 6.120 | 0.229 | 33.777 | 0.227 |
| Ridge | 6.261 | 0.151 | 34.764 | 0.174 |
| Equal Ridge/ExtraTrees blend | 5.963 | 0.250 | 33.266 | 0.265 |

Squared-error ExtraTrees has **12.9% commute MAE skill** and **13.5% Traffic Index skill**, with no negative OOF predictions. For commute time, absolute-error ExtraTrees is worse by **0.069 minutes mean fold MAE** and boosting by **0.184 minutes**, both losing in 5/5 folds. The equal blend wins 3/5 commute folds but is worse overall by 0.027 mean fold minutes. Ridge produces one negative prediction for each target. None of the new conventional approaches displaces the original tree model within this controlled comparison.

### 07: observed road attributes — group B

| Family | Cities with at least 50% known road-length coverage | Cohort coverage | Required | Result |
| --- | ---: | ---: | ---: | --- |
| Lanes | 188/342 | 54.97% | At least 70% | Skipped |
| Speed limits | 235/342 | 68.71% | At least 70% | Skipped |

The threshold requires at least 240 eligible cities. It was not relaxed after looking at results. Only the original-feature comparisons ran:

| Model | Time MAE (min) | Time R2 | Traffic MAE | Traffic R2 |
| --- | ---: | ---: | ---: | ---: |
| Training median | 6.819 | -0.002 | 38.323 | -0.025 |
| Original ExtraTrees | 5.937 | 0.267 | 33.136 | 0.267 |
| Original 32/16 MLP | 6.436 | -0.001 | 33.821 | 0.164 |

ExtraTrees exactly reproduces experiment 06's displayed scores; this is a repeat on the same inputs/protocol, not independent confirmation or an enrichment gain. The MLP predicts **-37.14 minutes** for Skopje, whose actual Time Index is **27.2**, while ExtraTrees predicts **24.61**. Negative outputs are retained in evaluation, not clipped away. Notebook 07 also recovers incomplete attribute-cache pairs into a separate run-local cache, preserving shared files and recording repairs.

### 08: small neural networks — group A

| Model | Time MAE (min) | Time R2 | Traffic MAE | Traffic R2 |
| --- | ---: | ---: | ---: | ---: |
| Training median | 6.816 | -0.003 | 38.281 | -0.025 |
| Reference 32/16 | 6.339 | 0.149 | 35.012 | 0.149 |
| Small 16 | 6.558 | 0.117 | 36.069 | 0.115 |
| Small 32 | 6.298 | 0.190 | 34.362 | 0.178 |
| Regularized 16 | 6.510 | 0.133 | 35.461 | 0.147 |
| Regularized 32 | 6.296 | 0.197 | 34.522 | 0.176 |
| 32/16 SmoothL1 | 6.511 | 0.129 | 34.842 | 0.163 |
| Inner-selected single | 6.482 | 0.151 | 34.958 | 0.139 |
| Inner-selected three-seed ensemble | 6.357 | 0.158 | 34.638 | 0.142 |

`small32` and `regular32` each have one 32-unit hidden layer and L1 loss. They differ in weight decay (0.001 versus 0.01); both use dropout 0.1. The best observed fixed commute preset, `regular32`, has **6.296 MAE / 0.197 R2**, versus the reference MLP's **6.339 / 0.149**, but improves MAE in only **2/5 folds**. The compatible 04 ExtraTrees remains better at **6.041 / 0.227**. For Traffic Index, `small32` improves MLP MAE from **35.012 to 34.362**, winning 3/5 folds, while 04 ExtraTrees remains better at 33.816.

Averaging the three predetermined seeds improves the inner-selected single commute model from **6.482 to 6.357**, but remains slightly worse than the original MLP and produces one negative commute prediction. Smaller 16-unit models and SmoothL1 do not improve the primary commute MAE. The best fixed preset is identified after inspecting development scores; it is not an unbiased final performance estimate.

### What the difficult cities show

For the 34 cities with commutes of at least 45 minutes, experiment 06 ExtraTrees has **12.456 minutes MAE**, with mean residual +12.456 minutes, showing underestimation; the matching median baseline has 16.899 MAE. For the 37 cities at or below 25 minutes, its MAE is 8.985, with mean residual -8.985 minutes, showing overestimation. This compression toward typical commutes persists after model changes.

On the CPU protocol, ExtraTrees predicts **40.73** minutes for Dhaka (actual **60.2**) and **35.02** for San Jose, Costa Rica (actual **63.3**). Main-road geometry omits travel demand, trip origins/destinations, transport modes, public transport and other conditions that may matter; these experiments do not establish which omission causes each error.

The audit finds Skopje's largest weak component contains **69.4%** of graph nodes, below its training fold's minimum of **93.7%**, with unusually low reachability and sparse coverage. This offers a plausible extrapolation explanation for unstable Ridge/MLP outputs, not proof of a wrong graph or label. Its audit has 11 named-city range flags. Many features are redundant: node/junction/segment counts correlate above 0.99, and clustering/transitivity correlate at 0.977. The displayed suspected-geometry-issue table is empty; structural validity does not establish complete city coverage. Experiment 05 could not attach compatible experiment 04 prediction artifacts, so it does not directly establish an error-range relationship for that run.

### Earlier Traffic Index approaches

Notebooks 01-03 also contain completed 342-city outputs. In 01, GraphSAGE mean fold MAE is **33.84 Traffic Index units**; 02's verified comparison favors engineered-feature ExtraTrees at **33.14** over its MLP (33.83) and GNN comparator (33.84). These are mean fold scores, not the pooled scores above. In 03, mean fold macro-F1 is **0.285** for logistic regression, **0.277** for the softmax MLP and **0.253** for the ordinal MLP. Classification scores describe five training-relative levels and cannot be compared numerically with regression errors. The archived 203-city runs remain historical context only.

## Project and data

| Path | Purpose |
| --- | --- |
| `notebook/01`–`03` | Original GNN regression, feature regression and ordinal classification |
| `notebook/04`–`08` | Commute reference, audit, robust regression, attribute eligibility and small neural models |
| `src/atlus/` | Shared alignment, extraction, preprocessing, models, evaluation, reports and inference |
| `configs/` | Reviewed city matching, geographic groups and road-download queue |
| `dataset/numbeo_traffic_index.csv` | Authoritative 342-city source, including all five Numbeo labels |
| `dataset/traffic_index.csv`, `dataset/roads/` | Aligned Traffic Index IDs/paths and directed main-road GraphML |
| `dataset/processed/` | Validated manifest, 334 groups, provenance and optional context tables |
| `tests/` | Synthetic validation, isolation, cache, training and reload checks |
| `graph_viewer/` | Local read-only GraphML viewer |

There are 343 GraphML files: 342 matched cities plus preserved Lagos outside the current label cohort. The 189 cities with reviewed population context do not define the modeling cohort. City identity, absolute location, demographics, rankings and other Numbeo labels never enter current predictors. Coordinates support GIS measurements/validation only. See [dataset details](dataset/README.md) and the [notebook guide](notebook/README.md).

Graphs are cropped main-road samples, approximately 20 km by 20 km around city centres, with some smaller preserved legacy coverage. Physical-road measures use conservative reciprocal pairing; directed routing retains direction. Genuine parallel roads remain. Crop hulls are coverage proxies, not official city boundaries. Unknown numeric statistics remain missing until training-only preprocessing.

## Run on Colab

1. Publish source and notebooks to the editable GitHub URL/ref. Use one source/package setup for comparisons.
2. Upload the complete unchanged `dataset/` folder to **`/content/drive/MyDrive/atlus/dataset`**. Preserve complete Drive run folders for cross-run integrity checks; notebook tables alone cannot replace them.
3. Open [05](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebook/05_graph_data_audit.ipynb), then run 06, 07 and 08 in fresh runtimes. Each can prepare its own verified inputs. Reproduce 04 separately when its reference artifacts are needed.
4. CPU is sufficient for 05-07; GPU is optional for 08's small MLPs. Preserve Colab's existing PyTorch/CUDA build. `RUN_FULL=False` prepares without predictive training. If using multiple runtimes, finish shared preparation first and verify exact package/fold compatibility before comparing their scores.

Evaluation uses five geographic outer folds, training-only imputation/indicators/scaling/target scaling, geographic inner tuning and group-disjoint neural stopping. Models are reinitialized and refitted on complete outer training folds before validation. Seed 42 controls model/sampling/stopping randomness; the neural ensemble averages seeds 42/43/44. Final settings use modes/median epochs from inner selections, never outer scores.

## Outputs, resume and inference

All generated artifacts remain under `DATASET_ROOT/outputs/` and are ignored by Git:

| Experiment | Output directory | Reviewed run |
| --- | --- | --- |
| 04 | `commute_structure/` | `run_c99e44f8bbb7` |
| 05 | `graph_data_audit/` | `run_2886c0840165` |
| 06 | `robust_graph_regression/` | `run_cc2f05250f11` |
| 07 | `road_attribute_features/` | `run_5b4fcac5a0eb` |
| 08 | `small_neural_models/` | `run_468950c4416e` |

Runs save aligned targets, feature schemas, folds, inner/stopping assignments, selections, histories, OOF predictions, metrics, plots, error/importance reports and target-specific fitted models. `followup_preparation/` shares verified raw features. Consolidated reports currently separate group B under `followup_comparison/protocol_2be623b6e5c8/` and group A under `protocol_46278010f249/`. Their `run_compatibility.csv` files document exclusions; reports reflect the runs completed at the time they were generated.

Resume only unchanged inputs, source, settings, packages and device with `RESUME_RUN=True`. Incompatible explicit IDs fail; changed automatic fingerprints select separate directories. Interrupted model tasks restart, while completed tasks are integrity-checked. Notebook 07 separately rebuilds incomplete attribute-cache pairs; changed graphs and stale/tampered completed caches still fail. Source CSVs, GraphML and prepared fingerprints are never edited to force reuse.

Graph-only inference with matching recorded source/packages:

```python
from atlus.followup_models import predict_graph

result = predict_graph(
    "new_city.graphml",
    "dataset/outputs/robust_graph_regression/run_cc2f05250f11/final/time_index/et_squared",
)
print(result)  # target, source column, name, units="minutes", prediction
```

Use the matching `final/traffic_index/...` folder for the reference target. Experiment 04 retains `atlus.commute_models.predict_commute_from_graph`; 01 and 03 retain their GNN/category inference APIs. Inference requires a comparable directed EPSG:4326 GraphML, positive observed lengths and saved preprocessing, without labels or demographic CSVs. Final all-city fits and existing-city reload demonstrations provide no independent test score.

## Local utilities and checks

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python graph_viewer/view_graph.py
```

Use `requirements-graph-features.txt` for 02-08, `requirements-gnn.txt` for 01 and `requirements-graphs.txt` for collection/preparation. Preserve an existing matched PyTorch build. [Viewer instructions](graph_viewer/README.md) describe the local desktop interface.

Prepared data is already current. After reviewing intentional source/configuration changes, rebuild derived tables explicitly:

```powershell
python -m atlus.prepare_data --dataset-root dataset --rebuild
```

This refreshes generated preparation tables, not source labels/roads. See [collection and provenance](dataset/README.md) for download/resume/audit commands. Do not mix the archived 203-city folds or old labels with current results.

MAE skill is `1 - model MAE / matching training-median MAE`; compare targets by skill and R2, not raw MAE in different units. Fold SD is descriptive, and related targets are not independent replications. All findings remain internal development estimates after repeated experimentation. Correlated features, cropped coverage, city-label boundary/date differences and user-contributed responses limit interpretation. Editing a drawn graph does not estimate the real effect of building a road.
