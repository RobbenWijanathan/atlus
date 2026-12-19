# Atlus notebooks

All eight notebooks contain executed outputs in the current branch. The current labeled cohort is **342 cities / 334 geographic groups**. Time Index (one-way commute minutes) is primary in 04-08; Traffic Index is a reference. Notebooks 01-03 retain their Traffic Index regression/classification tasks.

## Completed experiments

| Notebook | Question or approach | Recorded outcome | Protocol |
| --- | --- | --- | --- |
| [01_graph_traffic_index.ipynb](01_graph_traffic_index.ipynb) | GraphSAGE regression | Mean fold Traffic MAE 33.84; beats its graph-statistics Ridge baseline | B |
| [02_graph_features_traffic_index.ipynb](02_graph_features_traffic_index.ipynb) | 47 graph features; Ridge, ExtraTrees, MLP | ExtraTrees mean fold MAE 33.14; MLP 33.83; verified GNN comparator 33.84 | B |
| [03_graph_ordinal_traffic_index.ipynb](03_graph_ordinal_traffic_index.ipynb) | Five ordered Traffic Index levels | Mean fold macro-F1: logistic 0.285, softmax MLP 0.277, ordinal MLP 0.253 | A |
| [04_road_structure_commute_time.ipynb](04_road_structure_commute_time.ipynb) | Size versus full structure | ExtraTrees commute OOF MAE 6.041 / R2 0.227; full beats size in 5/5 folds | A |
| [05_graph_data_audit.ipynb](05_graph_data_audit.ipynb) | Missingness, coverage, unusual inputs | All cities retained; Skopje is outside training ranges; compatible 04 error artifacts unavailable | B |
| [06_robust_graph_regression.ipynb](06_robust_graph_regression.ipynb) | Different losses, boosting and fixed blend | Original squared-error ExtraTrees remains best: commute OOF MAE 5.937 / R2 0.267 | B |
| [07_road_attribute_features.ipynb](07_road_attribute_features.ipynb) | Observed lane/speed enrichment | Both families fail coverage; only original-feature models run | B |
| [08_small_neural_models.ipynb](08_small_neural_models.ipynb) | Six fixed presets plus inner-selected single/ensemble | Best observed fixed commute MLP 6.296 MAE; compatible 04 ExtraTrees remains better | A |

**A:** `protocol_a2181ea0d0ef`; **B:** `protocol_2d04a167700f`. Current CPU/GPU environments have different package fingerprints and different actual fold membership. Dhaka is in A fold 0 / B fold 2; Skopje is in A fold 1 / B fold 3. Same city count and seed do not make the groups interchangeable. Only compare methods within a verified matching protocol. Classification macro-F1 and regression MAE have different meanings.

The 5.937 versus 6.041 commute MAEs are not evidence of improvement across 06 and 04: the model is the original ExtraTrees and folds/environments differ. Within 06, absolute-error trees and boosting lose all five commute folds to its squared-error reference. Within 08, the best observed fixed MLP saves only 0.043 minutes versus the original MLP and wins 2/5 folds. The three-seed ensemble improves the inner-selected single model, but remains worse than the reference MLP for commute time.

Only 188/342 cities meet the lane coverage rule and 235/342 meet the speed rule, below the required 240 cities. Notebook 07 therefore supplies no evidence for or against enriched prediction. Its original ExtraTrees reproduces 06's scores. The incomplete-cache recovery in 07 preserves shared artifacts, writes separate verified replacements and records `attributes/cache_recoveries.json`.

See the [main README](../README.md) for every predefined 04/06/07/08 score, difficult-city examples and interpretation. Executed output tables are the local result source; complete prediction/model artifacts remain on Drive. Outputs are preserved, not cleared after this documentation review.

## Run again

1. Publish the source/notebooks to the editable `REPO_URL` / `REPO_REF`.
2. Copy the complete unchanged `dataset/` folder to `/content/drive/MyDrive/atlus/dataset`. Keep full Drive run directories if previous results should be verified/reused.
3. For the follow-up study, run **05 first**, then 06, 07 and 08. Each can prepare its own inputs; finish shared preparation before parallel runs. Rerun 04 only when its compatible reference is needed. For the original Traffic Index study, 01 then 02 enables its verified GNN comparison; 03 remains a separate task.
4. Use fresh Colab runtimes. CPU is sufficient for 05-07; a T4 is optional for 08. Preserve Colab PyTorch/CUDA. Matching package versions and exact saved `folds.csv` assignments are required for a joint comparison; freezing a common split manifest and environment is the next reproducibility step before a formal cross-run improvement claim.
5. `RUN_FULL=False` prepares without predictive training. `RESUME_RUN=True` reuses verified completed work only when inputs/source/settings/packages/device match. Never alter fingerprints to force reuse.

All preprocessing, target scaling, tuning and stopping are training-only; geographic groups cannot cross validation boundaries. Final fits use inner-selected settings and have no independent test score. The three-seed ensemble averages seeds 42/43/44 without selecting a winning seed.

## Output folders

All paths are relative to `DATASET_ROOT/outputs/`:

| Experiment | Directory | Reviewed run |
| --- | --- | --- |
| 01 | `graph_gnn/` | `run_e35c1c3ef2fc` |
| 02 | `graph_features/` | `run_b495be3bfafc` |
| 03 | `graph_ordinal/` | `run_5cbcbc75351e` |
| 04 | `commute_structure/` | `run_c99e44f8bbb7` |
| 05 | `graph_data_audit/` | `run_2886c0840165` |
| 06 | `robust_graph_regression/` | `run_cc2f05250f11` |
| 07 | `road_attribute_features/` | `run_5b4fcac5a0eb` |
| 08 | `small_neural_models/` | `run_468950c4416e` |

`followup_comparison/protocol_2be623b6e5c8/` contains the current 06/07 comparison; `protocol_46278010f249/` contains 04/08. Reports refresh as runs finish, so earlier notebook snapshots can list a then-unfinished run. Compatibility tables retain missing/incompatible runs with reasons; changed cohorts are never intersected.

Old notebook outputs have been cleared. Rerunning regenerates metrics, plots, error tables and result-based interpretations. Regression reports original-unit MAE/RMSE/R²; classification reports macro-F1, accuracy, balanced accuracy, class-rank MAE, quadratic kappa and per-class results. Binned regressors use each classifier fold's training-only cutpoints. Continuous and class-rank errors have different units. All results remain internal development estimates; older-cohort scores do not establish improvement on the expanded cohort.

## Simulation notebooks

| Notebook | Purpose | Additional input |
|---|---|---|
| [04](04_sumo_inbound.ipynb) | First inbound comparison | atlus_inbound_v1.npz |
| [05](05_road_network_v2.ipynb) | Grouped road model training | Verified inbound-v2.zip and digest |
| [06](06_sumo_results_analysis.ipynb) | R1 comparison and diagnostic plots | R1 prediction archive, manifest and aggregate metrics |

The notebooks are source files. Generated outputs and local GPU archives are excluded. The [results tables](../results/tables.md) can be read without those inputs.
