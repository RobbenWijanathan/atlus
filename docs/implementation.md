# Code and reproducibility guide

The research proceeds in two tracks. The first estimates an observed index. The second trains predictors against simulated service. Both use the package under [src/atlus](../src/atlus). The package layout preserves Python imports, serialized module names and paths written into experiment manifests. Run commands from the project root.

## Find an experiment

| Question | Source or entry point | What to inspect |
|---|---|---|
| Which graph belongs to a city? | [Dataset](../dataset/README.md) and [city catalog](../dataset/city_catalog.csv) | City keys, road coverage and split ownership |
| How did the original graph models compare? | [Direct prediction guide](../DIRECT_PREDICTION.md) and [notebooks](../notebook) | Numeric targets, descriptive graph features and ordinal thresholds |
| Does context help transfer? | [Country holdouts](../src/atlus/traffic_index_accuracy.py), [upper-tail analysis](../src/atlus/traffic_index_tail.py), [routing](../src/atlus/traffic_index_routes.py) and [speed correction](../src/atlus/traffic_index_ddl_speed.py) | Matched case lists and units before computing improvements |
| What constitutes a valid road drawing? | [Graph compiler](../src/atlus/simulation/graph_v2.py), [policy](../src/atlus/simulation/policy_v2.py) and [routing](../src/atlus/simulation/routing_v2.py) | Directed arcs, physical roads, permitted turns and partial traversals |
| How were the early results generated? | [Inbound plan](../src/atlus/simulation/plan_inbound_v2.py), [portable notebook](../notebook/05_road_network_v2.ipynb) and [R3 evaluation](../src/atlus/simulation/ann_v2_r3_results.py) | Grouped folds, high-demand error and stopping bounds |
| How are labels defined? | [Demand](../src/atlus/simulation/r4_demand.py), [simulation](../src/atlus/simulation/r4_simulation.py), [utility](../src/atlus/simulation/r4_score.py) and [replay](../src/atlus/simulation/phase6_replay.py) | Unserved journeys, arrival cutoff and score denominator |
| How are synthetic modifications paired? | [Layout generator](../src/atlus/simulation/r4_layouts.py) and [design registry](../src/atlus/simulation/r4_3d_design.py) | Parent identity, eligible variants, sampling and policy |
| How are large networks represented? | [C1 plan](../src/atlus/simulation/c1_plan.py), [graph preparation](../src/atlus/simulation/c1_graphs.py) and [input encoder](../src/atlus/simulation/c1_adapter.py) | Match scale, travel pattern and city grouping |
| How do the four fitted systems differ? | [Training contract](../src/atlus/simulation/c1_protocol.py), [spatial models](../src/atlus/simulation/c1_net.py), [routing prior](../src/atlus/simulation/c1_routing.py) and [tree comparison](../src/atlus/simulation/c1_evaluation.py) | Compare identical labels and input support |
| How are modifications tested? | [Interventions](../src/atlus/simulation/c1_interventions.py) and [validation](../src/atlus/simulation/c1_validation.py) | Check matching requests and compare against unchanged scores |
| Where is inference implemented? | [C1 scorer](../src/atlus/simulation/c1_score.py) | Verify model, input recipe and file digests before use |

## Rebuild the publication

Run these commands from a clean checkout with Python 3.14. No packages, network access or training hardware are required for this step.

```sh
python tools/reproduce.py
python tools/reproduce.py --write
git diff -- docs/modules.md results
```

The first command fails on a stale figure or index. The second regenerates them. The final diff should be empty for a matching checkout. The [module directory](modules.md) links each historical implementation under its original import name. Experiments use those names in serialized checkpoints and some verify the source files byte for byte.

| Evidence | What the command checks | Remaining uncertainty |
|---|---|---|
| City catalog | 342 distinct IDs | Coverage within each footprint |
| Inbound block | 51 cities with ten paired runs each, plus vehicle counts | Variation beyond those draws |
| Calibration | 616 unique ledgers with all offered requests accounted for | Physical realism of the traffic policy |
| Phase 4 | 178 bases per fold, each assessed once | Model fitting and selection |
| C1 | Complete family and source matrix, equal-source means, two-load means and paired changes | Individual predictions, bootstrap intervals and retraining |

For rounded means the tolerance is 0.01 point. Each input can move by at most 0.005 through rounding. Averaging preserves this bound and reporting the mean introduces up to another 0.005. The publication check cannot detect a consistently misreported aggregate. The [source tables](../results/tables.md) remain the evidence for C1.

## Test suites

| Directory | Coverage |
|---|---|
| [Simulation](../tests/simulation) | Road compilation, demand, routing and simulator checks |
| [Inbound predictors](../tests/surrogates) | Neural training, representations and checkpoint recovery |
| [Benchmark](../tests/benchmark) | Scale, infrastructure, paired designs and synthetic splits |
| [Transfer](../tests/transfer) | Phases 5–8, congestion and model comparison |
| [Multiscale](../tests/c1) | Source transfer, training contract and interventions |

The original direct prediction and catalog tests remain in the [test root](../tests). Use an unchanged working tree during resume checks. Historical run identities include Git status as well as input hashes and software versions.

## Environment and checks

Use a compatible PyTorch build for the machine. The experiments used Python 3.14 locally. The following example assumes the environment already provides PyTorch. SUMO runs also require the matching SUMO and netconvert binaries on PATH. Set SUMO_HOME to the installed SUMO data root. The catalog extras support the geospatial workflows. Historical device-specific launchers assume local paths and are optional.

```powershell
python -m pip install -r requirements-graphs.txt -r requirements-gnn.txt -r requirements-catalog.txt -r requirements-simulation.txt catboost
$env:PYTHONPATH = "src"
python -m pytest -q tests/c1
python tools/prepare_layouts.py
python -m pytest -q -rs tests
```

The layout command builds 72 seeded parents in a temporary directory, verifies the [parent hashes](../tools/layouts.sha256) and the 360-drawing manifest, then installs the verified set under `dataset/outputs/simulation/catalog/layouts_01`. It checks existing files in place and refuses to replace a partial or changed set. The original manifest used Windows line endings. The preparation command preserves those bytes on other platforms.

The [training strata](../tests/benchmark/training_strata.csv) contain 232 distinct combinations of group, base, split, phase, family and edit across 178 bases. They are the first occurrence of each combination in `train/pairs.csv` from the Phase 3F archive. No outcome columns enter the fold assignment. The [archive test](../tests/benchmark/test_simulation_r4_phase4.py) verifies both the original archive digest and this projection when the archive is present. Missing archives, training caches and optional graph dependencies appear in the skip report. A skipped check supplies no evidence of correctness.

For a focused reading of the numerical contract, start with the tests for grouped weights, checkpoints, intervention identity and metric graph semantics. The historical Python modules use family prefixes. The original inbound code uses ann and ann_v2, the synthetic and revised benchmarks use r4, later mechanism studies use phase6 through phase8, and multiscale studies use c1. Names such as R1 and Phase 1 belong to different sequences.

## Reproduction boundary

* The repository contains the supplied major-road cohort, release manifests, code, tests and aggregate results. The 342 entries are a catalog. Many studies used smaller matched subsets.
* A development result is conditional on its own source inventory, split and simulator convention. The earlier field studies also depended on external observations. The road catalog alone cannot reproduce these data.
* Local simulation archives, downloaded extracts, training checkpoints, credentials and GPU job logs are excluded. The [web runtime](../atlus-web/runtime/README.md) does include 12 exported inference bundles and packaged graphs for the demo. Some integration tests need the historical layout files under `dataset/outputs/simulation/catalog/layouts_01` and the training archive `dataset/outputs/r4-phase3f/r4_3f_dataset.zip`. The Phase 4 code checks its archive by SHA-256. Run the complete test suite with the corresponding fixtures available.
* Treat old experiment locks as historical provenance. Formatting can change file hashes even when values are unchanged. Use a new output directory and new manifest for a fresh run. Do not rewrite historical checksums to force a match. The C1 scorer depends on the exact bytes of its adapter, model and route recipes.
* C1 checkpoints contain eligible drawings and workload support at a particular time. Older launchers can contain fixed campaign dates. Running them unchanged does not recreate a historical allocation. A trained scorer requires a compatible export with model.json and either weights.pt or tree.cbm. The demo bundles these exports under `atlus-web/runtime/models`; they do not contain the original training panels or optimizer state.
* For score verification, compare the independent request ledger with [SUMO trip output](https://sumo.dlr.de/docs/Simulation/Output/TripInfo.html). Completed trips alone cannot recover the offered denominator. Before publishing a new comparison report exclusions, conversion warnings, bank counts, group counts and failures to insert vehicles.

## Interpretation

An error of three points means a mean absolute difference of three on the indicated scale. It does not imply 97% accuracy. A predictive model may improve on an absolute error metric and still recommend the wrong road change. Report closure and connection results separately, retaining repeated effects and unstable signs.
