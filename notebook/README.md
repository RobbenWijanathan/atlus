# Road-graph experiments: 342 cities

**Current approach:** [04_road_structure_commute_time.ipynb](04_road_structure_commute_time.ipynb) predicts average one-way commute time (primary) and Traffic Index (reference), comparing four size/coverage features against all 47 graph measurements. It evaluates a median baseline, Ridge/ExtraTrees with both feature sets, and a full-feature MLP. It runs independently; notebooks 01-03 below preserve the earlier approaches.

For experiment 04, upload the complete unchanged `dataset/` folder to `MyDrive/atlus/dataset`, publish the updated source and notebook to the configured GitHub ref, and run all cells in a fresh Colab runtime. Outputs go to `dataset/outputs/commute_structure/<run_id>/`. The notebook checks all 342 cities/334 groups and common folds, supports preparation-only mode/resume, generates target-aware metrics and interpretations, saves final models, and checks offline inference. See the root README for details.

Copy this project's complete `dataset/` folder to `MyDrive/atlus/dataset`. Publish the updated notebooks, `src/`, `configs/` and requirements to the GitHub ref selected by `REPO_REF`. Open each notebook in a fresh Colab runtime, keep the default paths, and run all cells in order.

| Order | Notebook | Original approach |
| --- | --- | --- |
| 1 | [01_graph_traffic_index.ipynb](01_graph_traffic_index.ipynb) | GraphSAGE regression; mean, median and graph-statistics Ridge baselines |
| 2 | [02_graph_features_traffic_index.ipynb](02_graph_features_traffic_index.ipynb) | 47 graph measurements; mean, median, tuned Ridge, ExtraTrees and MLP regression |
| 3 | [03_graph_ordinal_traffic_index.ipynb](03_graph_ordinal_traffic_index.ipynb) | Same 47 measurements; five ordered levels, conventional/softmax/ordinal classifiers and binned regression |

Each notebook requires **all 342 labeled cities**, currently **334 geographic groups**, and verifies the same five outer folds, seed 42 and 20% group-disjoint inner stopping split. The shared protocol is saved under `dataset/outputs/comparison/`. Invalid graphs stop comparison after an exclusion report; missing context or undefined numeric features do not remove cities. Imputation/scaling, tuning, early stopping and label cutpoints remain training-only.

Notebooks work independently. Running **01 → 02 → 03** lets automatic discovery include matching regression OOF predictions and verified feature caches. Selection uses provenance and recency, never scores. Older cohorts are skipped; cities are never intersected with historical predictions. Set previous-run settings to a specific matching run path to pin reuse, or `None` to disable it.

Results stay in separate `dataset/outputs/graph_gnn/`, `graph_features/` and `graph_ordinal/` run directories. Data/source changes create new automatic run IDs; unchanged runs can resume. Keep the same source revision, packages, settings and dataset across all three. Set `RUN_FULL=False` for preparation only.

Old notebook outputs have been cleared. Rerunning regenerates metrics, plots, error tables and result-based interpretations. Regression reports original-unit MAE/RMSE/R²; classification reports macro-F1, accuracy, balanced accuracy, class-rank MAE, quadratic kappa and per-class results. Binned regressors use each classifier fold's training-only cutpoints. Continuous and class-rank errors have different units. All results remain internal development estimates; older-cohort scores do not establish improvement on the expanded cohort.
