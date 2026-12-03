> Historical guide. Use the repository's main README for the current workflow. Some paths and preparation scripts below belong to the original dataset layout and are no longer present.

# Atlus: Traffic Index from city road graphs

The current project uses one main-road network graph per city to predict that city's numeric Traffic Index.

## Simple graph dataset

The prepared dataset contains only:

- `dataset/roads/<qualified_city>.graphml`: directed road graphs, retaining parallel roads and their original attributes.
- `dataset/traffic_index.csv`: `City`, the original `Traffic Index`, and the matching relative `graph_file` path. Full city names retain country and state where supplied.

Roads are limited to motorway, trunk, primary, secondary, and their link roads. Graphs are cropped by retaining nodes inside an approximately 20 km by 20 km city-centre box. This is a consistent centre sample, not an official urban-area polygon. Existing source coverage may be smaller, and cropping cannot add roads absent from the original graph. Each graph records its centre, centre source, and crop policy. Anchorage has an explicit reviewed urban-centre point because the coordinate table's municipal point misses the built-up road network. Where a unique country-qualified city point is unavailable, the original graph's bounding-box midpoint is recorded as a fallback.

On the original dataset, prepare and verify all graphs with:

```powershell
conda activate atlus-graphs
python prepare_dataset.py --check
python prepare_dataset.py
```

For a first installation, create the environment before activating it:

```powershell
conda create -n atlus-graphs --strict-channel-priority -c conda-forge python=3.12 "osmnx>=2,<3" pandas pyproj -y
```

`--check` prepares and reloads graphs in temporary storage without replacing the original dataset. The command without `--check` replaces `dataset/` after every graph and label passes validation, then **deletes the other dataset contents**, including images and demographic tables. Failed preparation preserves the original dataset and lists cities needing review. The script stops if the simplified dataset already exists. Source code and saved results outside `dataset/` are preserved. No training or new road downloads occur during preparation.

The image experiments below document earlier work and require the previous dataset layout. They are not graph-model training notebooks.

## Earlier image experiments

**New: [Experiment 02 — road images + city context in Colab](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebooks/02_traffic_with_city_context.ipynb).** It compares image-only, numeric-only and combined models on the same cities. The combined model requires an image **and supplied urban-centre statistics**. See the experiment 02 guide below; no performance improvement has been established yet.

[Open in Colab](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebooks/01_traffic_from_road_images.ipynb)

The current notebook predicts a city's numeric Traffic Index from a rendered road-network image using frozen ResNet18 features and Ridge regression. It compares the model with a training-mean baseline using metropolitan groups for evaluation.

## Run in Colab

1. Push your reviewed code changes to GitHub, then open the notebook using the link above. Select the branch containing your changes if it differs from `main`.
2. Choose a GPU runtime if available; CPU is supported.
3. Run the setup cells and mount Google Drive.
4. Put the dataset under `MyDrive/atlus/dataset`, preserving its existing structure:

   ```text
   MyDrive/atlus/
     dataset/
       city_quality/city_traffic.csv
       city_visuals/osm_city_data/<city>/<city>_roads.png
       city_visuals/osm_city_data/<city>/<city>_roads.graphml
     output/
       <run_id>/
   ```

5. Use these settings in the notebook:

   ```python
   DATASET_ROOT = Path("/content/drive/MyDrive/atlus/dataset")
   OUTPUT_ROOT = Path("/content/drive/MyDrive/atlus/output")
   RESUME_RUN = None
   ```

6. Run the cells in order. Review matching exclusions and preprocessing examples before training. Use development cross-validation for model selection; preserve the final test benchmark.

## Persistent results

Each new run creates a unique folder at:

```text
/content/drive/MyDrive/atlus/output/<run_id>/
```

Models, metrics, predictions, plots, manifests, matching reports, feature caches, split assignments, and run configurations are saved there. The folder also records package versions, source provenance, and CNN weights. These files survive Colab runtime termination.

Rerunning setup in the same session reuses its current run folder when it belongs to the configured output root. To start another run in that session, set `RESUME_RUN = None`, run `globals().pop("RUN_DIR", None)`, and rerun the setup cell. Existing results are kept.

To resume an interrupted run, set:

```python
RESUME_RUN = OUTPUT_ROOT / "YOUR_RUN_ID"
```

Use the same source, settings, and data. The workflow rejects incompatible cached artifacts. Runs created before the output-path change remain at their original locations; to resume one, provide its actual full path explicitly.

## Reload a model without retraining

Mount Drive and set up the source code and dependencies recorded in the saved run. Skip data preparation and training, then call:

```python
from atlus.inference import predict_traffic_index

score = predict_traffic_index(
    "/content/drive/MyDrive/atlus/new_city_roads.png",
    "/content/drive/MyDrive/atlus/output/YOUR_RUN_ID",
)
print(score)
```

The saved model directory must contain `ridge.joblib`, `cnn_config.json`, and `cnn_state.pt`. This image-only model needs no CSV or GraphML at inference. A prediction on an existing training image is a demonstration, not evaluation on an unseen city.

MAE and RMSE use original Traffic Index units; R² can be negative. Compare results against the baseline. The score is an experimental city-level estimate rather than a live traffic measurement.

## Local execution

Install `requirements-colab.txt` and a compatible PyTorch/torchvision pair in your environment. From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m atlus.run --dataset-root dataset --output-root output --audit-only
python -m atlus.run --dataset-root dataset --output-root output
```

Local runs save under the explicitly configured local `output` directory. To persist a local run to Drive, pass the path to your mounted/synced Drive output directory instead.

## Experiment 02: road image and urban-centre context

The new notebook is `notebooks/02_traffic_with_city_context.ipynb`. Reusable matching is in `src/atlus/city_context.py`; orchestration, models and inference are in `src/atlus/context_experiment.py`. The first notebook, its executed outputs, image preprocessing and image-only prediction API are preserved.

The target remains the original numeric `Traffic Index` from `city_quality/city_traffic.csv`. Only `City` and `Traffic Index` are read from that file. The three numeric predictors are an explicit allowlist:

| Feature | Units | Source / calculation |
|---|---|---|
| `population` | people | GHSL General Characteristics `Urban centre population (people) - 2025` (`GC_POP_TOT_2025`) |
| `population_density_people_per_km2` | people/km² | Population divided by `Urban centre area (km2) - 2025` (`GC_UCA_KM2_2025`) |
| `road_density_km_per_km2` | km/km² | Infrastructures `Road network density (m/m2) - 2024` (`IN_ROA_DEN_2024`) × 1,000 |

For example, 100,000 metres of roads over 20 km² is 0.005 m/m² = 5 km/km². The pipeline checks the conversion against `Total road length (m) - 2024` (`IN_ROA_LEN_2024`) / 1,000 / area when length is available. It allows 2% relative plus 0.02 km/km² absolute rounding tolerance. Raw strings, parsed source values, area, length, density, source headers, indicator codes and years remain in the audit/manifest. Readable CSV names are checked against `column_dictionary.csv`; GPKG original codes are handled explicitly.

Rank, commute time, all other traffic-file columns, survey indices, city/country/region names, IDs, coordinates and matching confidence never enter the feature matrix. This avoids target-related leakage and keeps the initial question focused. Population and road density are context variables, not direct measurements of traffic demand or road capacity. The 2025 population/area and 2024 roads also differ in reference year; the traffic-label and map dates may differ or be unavailable.

### Matching and boundaries

The existing image manifest supplies stable country/region-qualified city IDs, validated images/targets, graph bounds and metro groups. GHSL themes join one-to-one on `Urban centre ID`; duplicate/missing IDs stop the run, and unmatched theme IDs are reported. Names are normalized without losing the existing Cluj-Napoca handling. London UK, Vancouver Canada and San Jose California retain their existing reviewed image matches.

A GHSL match requires country plus an exact main/list name and geographic verification, or an explicit override in `configs/ghsl_overrides.csv` with recorded evidence. Coordinates come from a unique name/country-qualified `worldcities` record inside the map bounds (0.05° tolerance), otherwise from the graph bounding-box centre. Administrative region is recorded as evidence; map location resolves homonyms without guessing region abbreviations. No worldcities population is read. The GHSL polygon must intersect the map bounds and be within 2 km of the verification point; this fixed tolerance accommodates its raster-derived boundary. No fuzzy, nearest-only or first-of-many match is accepted.

The General Characteristics GPKG is inspected in its declared ESRI:54009 CRS. Invalid/empty polygons are reported and excluded, not silently repaired. The checked rules and explicit overrides form the reviewed matching policy; candidate evidence remains available for further review. An urban centre can contain multiple administrative cities. In particular, the Brooklyn override identifies New York's centre but does **not** bypass a failed geometry check. These are urban-centre context values, not necessarily the population inside each road image. A bounding-box check establishes location, not exact footprint equivalence.

Primary inclusion requires all three finite valid numeric features, positive population/area and nonnegative road density. Textual missing markers and failed parsing remain missing, never zero. Review thresholds exclude population outside 1,000–100,000,000 people, area outside 1–100,000 km², population density outside 10–100,000 people/km², or road density above 100 km/km². These are conservative review rules, not physical limits. All exclusions have reports; there is no imputed secondary experiment.

Local data audit at implementation: **190 of 203 validated image cities retained; 13 excluded**. Ten exclusions involve invalid/unavailable matching polygons (Auckland, Brooklyn, Hong Kong, Istanbul, Lisbon, Liverpool, New York, Sydney, Taipei, Tallinn), two fail geographic tolerance (Anchorage, Muscat), and Asheville has no qualifying candidate. No matched city was excluded for numeric validity. These are input-dependent audit observations, not expected counts enforced by code.

### Evaluation and interpretation

The original notebook records development MAE about 40.35 for the mean baseline and 39.13 for image Ridge, test MAE about 42.30 and 40.85, image test R² about 0.035, and alpha 10,000. These remain historical observations on the earlier cohort, not acceptance targets or a controlled comparison with the smaller new cohort.

The actual original Colab run recorded in that notebook is:

```text
/content/drive/MyDrive/atlus/outputs/20261202T153321Z_d9ccfb0e
```

Set `ORIGINAL_RUN_DIR` to this run (or its relocated copy). It must contain `manifest.csv`, `splits.csv`, and `splits_metadata.json`. The loader validates their hashes and compares current city IDs, targets, image hashes, graph hashes, paths and metro groups. It never reconstructs test membership from a seed. The separately available local validation split has 161/42 cities but different baseline CV scores, so **it is not assumed to be the executed Colab benchmark**.

Metro relationships and shared GHSL centres are combined transitively across the full validated manifest, including matched cities with invalid numeric values. If a connected group crosses the original development/test boundary, every member is quarantined; no city is moved to another partition. The original benchmark is preserved. CV uses only the remaining original development cities and rebuilds group folds for the complete-case cohort. Five folds are used when supported; fewer are explicitly recorded if necessary. Each validation fold needs at least two cities for R².

The local split audit had no cross-boundary conflicts, with 149 development cities / 146 groups and 41 test cities / 38 groups after matching. **The actual Colab split compatibility must still be checked by the new notebook.** Do not interpret these local partition counts as verified counts for the historical Colab run.

Every primary model uses identical development cities and folds:

- Training-mean and training-median `DummyRegressor` baselines.
- Population-only diagnostic: log1p, StandardScaler, Ridge.
- Numeric-only: the three allowlisted predictors, log1p, StandardScaler, Ridge.
- Image-only: the same frozen pretrained ResNet18 features, StandardScaler, Ridge.
- Combined: separately scaled image and log1p numeric blocks, then Ridge.

The shared image transform removes plotting margins, preserves all visible roads and aspect ratio, pads, resizes to 224 × 224, converts to RGB, and applies the exact pretrained ImageNet normalization. No default center crop, augmentation or source-image modification is used. Extraction stays frozen, in evaluation mode and inference mode.

The small fixed alpha grid is `0.01, 0.1, 1, 10, 100, 1000, 10000, 100000, 1000000`. MAE selects alpha within each model and compares approaches using development results only. Learned scaling is inside training-fold Pipelines/ColumnTransformer. Selected fold results, sample standard deviations, city/group counts, OOF predictions and paired fold MAE differences are saved. A negative `combined_minus_numeric` difference favors combined. The final estimators refit on development only.

Selected CV/OOF scores are model-selection estimates, not nested-CV estimates or independent confirmation. Five fold scores are not independent observations for a significance claim. MAE/RMSE use original Traffic Index units; R² may be negative. Percentage error reduction is not accuracy, and wider prediction spread alone is not improvement. If numeric-only matches or beats combined, the image has not demonstrated added predictive value. The summary reports this outcome automatically.

`RUN_FOLLOWUP_TEST=False` by default. Optional follow-up requires frozen model choices and no geographic boundary conflict, writes separate `followup_*` reports, and loads existing results on identical reruns. It is explicitly a benchmark on a **previously inspected test set**. Stronger confirmation needs genuinely new cities or a separately justified evaluation design.

### Start the new Colab experiment

1. Review changes and publish manually. No commit, push, reset or branch deletion was performed by this implementation. For example, from the repository root, choose a new branch name and run:

   ```bash
   git switch -c experiment/city-context
   git add README.md requirements-context.txt configs/ghsl_overrides.csv src/atlus/city_context.py src/atlus/context_experiment.py src/atlus/inference.py tests/test_context_experiment.py notebooks/02_traffic_with_city_context.ipynb
   git commit -m "Add city-context traffic regression experiment"
   git push -u origin experiment/city-context
   ```

   These explicit paths leave the pre-existing original-notebook and ignore-rule edits unstaged. Review your existing staging area before committing.
2. Open [experiment 02 on main](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebooks/02_traffic_with_city_context.ipynb) after publishing there, or [the example experiment branch](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/experiment/city-context/notebooks/02_traffic_with_city_context.ipynb) after pushing the example branch. Links work only after that source exists remotely.
3. In the settings cell, set `REPO_REF` to your published branch or exact commit. Check `DATASET_ROOT`, `OUTPUT_ROOT`, `ORIGINAL_RUN_DIR`; normally leave image size 224, batch size 16, five folds, seed 42, `RESUME_RUN=None`, and `RUN_FOLLOWUP_TEST=False`.
4. Choose a Colab GPU if available. Run sections 1–5 to inspect the runtime, clone the configured source, install `requirements-context.txt` without replacing torch/torchvision, mount Drive and create the run.
5. Run sections 6–8 to audit images/targets/GHSL, inspect matching exclusions and groups, and inspect development distributions/preprocessing. Resolve failed validation before proceeding; never bypass a fingerprint mismatch.
6. Run sections 9–11 for validated cache reuse or extraction, common-cohort CV, model selection, development refitting and diagnostics. Leave section 12's follow-up disabled. Run sections 13–15 for inference demonstrations and reload.

The Drive dataset must include the existing `city_quality`, `city_visuals`, `city_master/worldcities.csv`, GHSL General Characteristics CSV **and GPKG**, Infrastructures CSV, and `city_ghs_urban/column_dictionary.csv`. Relative structure is unchanged.

### Persistent artifacts and safe resume

Every new experiment writes to `MyDrive/atlus/outputs/<run_id>/` (plural **outputs**, as requested for experiment 02). The earlier experiment documentation above retains its existing singular `output` configuration. Generated artifacts are already covered by repository ignore rules.

Artifacts include image audit; matching, unmatched, ambiguous, duplicate, invalid-numeric, shared-centre and exclusion reports; source definitions and raw values; comparison manifest; override/configuration snapshots; original/new split assignments and conflicts; input fingerprints; CNN features or a validated source reference plus a run-local copy; exact encoder state/configuration; fitted mean/median/population/numeric/image/combined estimators; numeric schema/order; selected hyperparameters; fold scores; OOF predictions; paired differences; metrics; plots; run settings, package versions, source Git commit and dirty status. Residuals always mean `actual - predicted`. Test errors, if requested, are separate from development errors.

`IMAGE_CACHE_DIR="auto"` validates the historical cache and explicitly explains any rejection before fresh extraction. An explicit path requires a compatible cache; `None` forces new extraction. Validation includes ordered IDs, image hashes, preprocessing, weight identity, encoder hash, relevant package versions and extraction source. Subset rows are selected strictly by city ID.

To resume, set `RESUME_RUN` to the existing context run with identical source/settings/data/packages. Rerunning in the same session reuses its current `RUN_DIR`. To start fresh in that session set `RESUME_RUN=None`, execute `globals().pop("RUN_DIR", None)`, and rerun setup. Old artifacts remain intact. Fingerprint/content mismatches stop reuse, and metadata is never rewritten to pretend incompatible artifacts match.

### Combined prediction and fresh-runtime reload

```python
from atlus.inference import predict_traffic_index_with_context

# Replace these placeholders with verified, compatible urban-centre statistics.
population = YOUR_POPULATION_IN_PEOPLE
area_km2 = YOUR_URBAN_CENTRE_AREA_KM2
road_density = YOUR_ROAD_DENSITY_KM_PER_KM2

score = predict_traffic_index_with_context(
    image_path="/content/drive/MyDrive/atlus/new_city_roads.png",
    population=population,
    urban_area_km2=area_km2,
    road_density_km_per_km2=road_density,
    model_dir="/content/drive/MyDrive/atlus/outputs/YOUR_CONTEXT_RUN_ID",
)
print(score)  # float, original Traffic Index units
```

Population density is derived from supplied population / area. All three numeric predictors are required, and population/area should describe a compatible urban centre. A model cannot infer these statistics from an arbitrary uploaded road image. The notebook also demonstrates a real audited development city, explicitly labeled as a training-city demonstration, not unseen evaluation.

For a fresh runtime, run notebook sections 1–4 using the recorded source commit and package versions, set `RELOAD_MODEL_DIR` and the `NEW_*` inputs, and run section 15 directly. Skip preparation/training. No traffic CSV, GHSL table, GraphML or demographic lookup is needed at prediction time. The saved CNN state avoids downloading pretrained weights. Required inference files are `combined.joblib`, `cnn_state.pt`, `cnn_config.json`, `numeric_schema.json`, `fit_config.json`, `inference_encoder.json`, `model_seal.json`, and `encoder_seal.json`; keeping the whole run is easiest. Only load trusted joblib/torch files.

The original API `predict_traffic_index(image_path, original_model_dir)` still uses the first experiment's `ridge.joblib` and CNN artifacts. The second experiment's `image.joblib` is its same-cohort comparison estimator, accepting the explicitly named feature DataFrame; it is not a replacement for original saved artifacts.

### Local checks and execution

```powershell
python -m pip install -r requirements-context.txt
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m atlus.context_experiment --dataset-root dataset --original-run-dir PATH_TO_ACTUAL_PRIOR_RUN --output-root outputs/context --audit-only
# To train, install a compatible torch/torchvision pair separately and omit --audit-only.
```

The CLI uses the same source and never evaluates the test set automatically. `--resume-run` resumes, and `--cache-dir` requests a compatible existing CNN cache. The local validation run in `outputs/local_validation` can be used for **local audit checks only**; its partitions are not certified as the historical Colab partitions.

Feasible implementation checks include ambiguity rejection, one-to-one theme joins, units/missing values, predictor allowlisting, transitive grouping/quarantine, shared cohorts/folds, ID alignment, training-only preprocessing, development-only fitting, serialized estimator/API prediction with a known stub embedding, and stale artifacts. Actual CNN reload tests are conditional on torch/torchvision. No full local training or new Colab execution was performed, so no combined-model score or improvement is claimed.

### Common failures

| Failure | Specific fix |
|---|---|
| Notebook/source missing on GitHub | Publish the files; choose that branch/commit in both the Colab URL and `REPO_REF`. |
| Historical run missing or mismatched | Locate the actual original manifest/splits/metadata. Do not recreate membership from the seed or substitute local validation splits. |
| Readable GHSL columns missing | Restore the expected CSVs and dictionary; do not substitute indicator codes without reviewing the contract. |
| Ambiguous/unmatched city or invalid polygon | Inspect candidate/location/geometry reports; add evidence-backed overrides only when valid. Invalid geometry remains excluded under this policy. |
| Missing, negative or implausible numbers | Check raw values and units. Do not impute zero or mix worldcities population with GHSL. |
| Stale context/cache/model or changed packages | Restore recorded source, versions and inputs, or start a fresh run. Never edit hashes to bypass checks. |
| Geographic boundary conflict | Review `split_conflicts.csv`; whole connected groups are quarantined and follow-up is blocked. |
| CUDA out of memory | Lower `BATCH_SIZE` in a fresh run or use CPU. |
| torch/torchvision import/operator error | Start a clean Colab runtime with its matched installation; avoid upgrading one independently. |
| Combined fails to beat numeric-only/baselines | Report that result. Do not assume better prediction or tune against the inspected test set. |
