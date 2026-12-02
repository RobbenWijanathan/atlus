# Atlus — traffic from road-network images

[Open in Colab](https://colab.research.google.com/github/RobbenWijanathan/atlus/blob/main/notebooks/01_traffic_from_road_images.ipynb)

Atlus predicts a city's numeric **Traffic Index** from a rendered road-network image. Input: a city-wide map with white roads on a black background. Output: one number in the original index units. This is not a percentage, live congestion detection, street-photo analysis, or neighborhood prediction.

The first pipeline compares a constant training-mean baseline with **frozen ImageNet ResNet18 features + Ridge regression**. ResNet18 extracts visual patterns; Ridge maps them to a traffic score. Only the image is needed at inference. GraphML checks geographic identity and overlap; it is not a feature. No demographic or other traffic CSV columns enter the models.

## Files

```text
notebooks/01_traffic_from_road_images.ipynb  Complete Colab workflow
src/atlus/data.py                         Audit, matching, portable manifest
src/atlus/preprocessing.py                Shared full-network image transform
src/atlus/splits.py                       Persisted metropolitan group splits
src/atlus/features.py                     Frozen CNN and validated feature cache
src/atlus/training.py                     Development CV, refit, final evaluation
src/atlus/evaluation.py                   Metrics, tables, plots
src/atlus/inference.py                    Image-only saved-model prediction
src/atlus/run.py                          Run metadata and local entry point
configs/city_overrides.csv                Explicit homonym/location decisions
configs/metro_groups.csv                  Reviewable metropolitan groups
tests/test_pipeline.py                   Correctness and reload checks
requirements-colab.txt                   Retains Colab's PyTorch installation
```

## Start training in Colab

1. **Publish the new code to your GitHub repository yourself.** Review, commit, and push the implementation. Nothing has been committed or pushed automatically. Stage only the code/configuration files, not datasets or outputs:

   ```bash
   git add README.md .gitignore requirements-colab.txt src/atlus configs notebooks/01_traffic_from_road_images.ipynb tests
   git diff --cached --stat
   git commit -m "Add image-only traffic regression pipeline"
   git push origin main
   ```

   If using another branch, push that branch and replace `main` in the Colab link and `REPO_REF`. Existing tracked datasets are preserved. No new dataset upload to GitHub is needed. The ignore rule prevents new additions but does not untrack existing files.

2. **Copy the dataset to Google Drive** with exactly this layout (no extra nested `dataset` folder):

   ```text
   MyDrive/
     atlus/
       dataset/
         city_quality/
           city_traffic.csv
         city_visuals/
           osm_city_data/
             london/
               london_roads.png
               london_roads.graphml
             cluj-napoca/
               cluj-napoca_roads.png
               cluj-napoca_roads.graphml
             ...
       outputs/                  Created automatically
       new_city_roads.png         Optional inference image
   ```

   Other datasets may stay alongside these; they are unused. Source data is read only.

3. Open the **Open in Colab** link above after pushing. Alternatively, use File → Open notebook → GitHub in Colab and enter `RobbenWijanathan/atlus`.
4. Select Runtime → Change runtime type → GPU (such as T4). CPU works if no GPU is available.
5. Run the runtime check, repository bootstrap, and Drive mount cells. Approve your Drive access. A sparse Git clone checks out the source without downloading tracked dataset contents.
6. Edit the single **All user-editable settings** cell:

   | Setting | Default / purpose |
   | --- | --- |
   | `REPO_URL` | `https://github.com/RobbenWijanathan/atlus.git` |
   | `REPO_REF` | `main`; prefer the pushed commit SHA for exact reproduction |
   | `DATASET_ROOT` | `/content/drive/MyDrive/atlus/dataset` |
   | `OUTPUT_ROOT` | `/content/drive/MyDrive/atlus/outputs` |
   | `RANDOM_SEED` | `42` |
   | `IMAGE_SIZE` | `224` |
   | `BATCH_SIZE` | `16`; reduce for limited GPU memory |
   | `TEST_FRACTION` | `0.20` of groups; city fraction may differ |
   | `CV_FOLDS` | `5` |
   | `RESUME_RUN` | `None`, or an existing run directory |
   | `NEW_IMAGE_PATH` | `None`, or a new map's full Drive path |

7. Continue **in cell order**: validate → inspect matching → create/reload splits → inspect development preprocessing → mean baseline CV → CNN features → Ridge CV/refit → final test → saved artifacts → inference. The settings resolution cell ensures imports use the configured clone.
8. Read exclusions and inspect the development preprocessing examples before continuing. Thin roads should remain visible. Do not change preprocessing or splits based on final test performance.
9. Keep the printed run folder. Results survive runtime termination under `MyDrive/atlus/outputs/<run-id>/`.

## Data checks and geographic grouping

Local inspection on 2026-12-02 found **206 traffic rows, 203 PNGs, and 203 GraphMLs**. All 203 validated images were 1600 × 1600. Traffic Index ranged from **69.6 to 348.5**. These are observations, not hardcoded requirements: each run recomputes counts, ranges, dimensions, hashes, validity, and matches.

| Map folder | Matched CSV city | Excluded homonym without its own image |
| --- | --- | --- |
| `london` | London, United Kingdom | London, Canada |
| `vancouver` | Vancouver, Canada | Vancouver, WA, United States |
| `san_jose` | San Jose, CA, United States | San Jose, Costa Rica |

Actual longitude/latitude bounds and readable evidence are in `configs/city_overrides.csv`; the audit verifies the graph location against them. Cluj-Napoca hyphens normalize consistently. Full city IDs retain country and supplied administrative region. Ambiguity never falls back to the first matching row. Every exclusion is recorded.

Reviewed groups cover Brooklyn–New York; San Francisco–Oakland–San Jose; Delhi–Gurgaon; Dubai–Sharjah; Brisbane–Gold Coast; and Guangzhou–Shenzhen–Hong Kong. Other cities use their full stable IDs as groups. Actual graph bounds overlap for Brooklyn–New York, Delhi–Gurgaon, Dubai–Sharjah, and Hong Kong–Shenzhen. A new ungrouped overlap stops execution for review. Bounding boxes are a conservative screen, not proof of metropolitan independence; review groups when adding cities.

The current default split contains 161 development cities in 156 groups and 42 test cities in 39 groups. Five development validation folds contain 32–33 cities each. Counts are recomputed for every run.

## Preprocessing and selection

The shared transform removes the outer white plotting frame, bounds the entire visible road network, preserves aspect ratio, pads with black, resizes with Lanczos, converts to RGB, and applies `ResNet18_Weights.IMAGENET1K_V1` normalization. It has no center crop and never overwrites source images. Blank/corrupt maps fail clearly. Clean black-background maps are supported; arbitrary basemaps and photographs are not.

Geographic extents and road coverage differ: equal pixel dimensions do not establish a common physical scale. No augmentation is used. Future augmented views must stay in their source city's group and do not increase the number of independent cities.

Approximately 20% of groups form one untouched test set. Five-fold group CV on development cities selects Ridge alpha from `0.01, 0.1, 1, 10, 100, 1000, 10000` using MAE. Every fold fits its own `StandardScaler → Ridge`. The selected pipeline is refitted on all development data. The mean baseline uses each fold's training mean, then the full development mean for final testing.

The externally pretrained CNN is frozen, in evaluation mode, and used under inference mode. Each image produces 512 features. Encoding test images with this fixed encoder learns nothing from this dataset. No imputation or learned feature selection is needed. Feature caches validate city ordering, image content hashes, preprocessing, source implementation, package versions, encoder state, and extraction settings. Saved splits validate manifest and configuration.

## Interpret the results

- **MAE:** mean absolute error in original index units. MAE 20 means an average miss of 20 Traffic Index units, not 20% error.
- **RMSE:** also in index units; emphasizes larger misses.
- **R²:** variance-explanation score; may be negative. There is no accuracy percentage.
- **CV mean ± standard deviation:** variation across development folds, not a confidence interval. Selected CV scores are model-selection estimates, not unbiased final performance.
- **Final test:** both models use identical held-out cities after selection. Lower MAE/RMSE is better; higher R² is better. The report explicitly states whether Ridge improves on mean-baseline MAE.
- **Residual:** `actual − predicted`; positive means underprediction. Largest errors describe failures, not a basis for retuning on this test set.

Plots show development target distribution, preprocessing examples, final actual versus predicted with an identity line, and residuals versus predictions. These are experimental city-level estimates. Road geometry alone does not measure commuting demand, transit use, or real-time congestion. ImageNet features may transfer poorly to road maps. Fine-tuning and graph-statistics models are future experiments, not part of this implementation. If test results guide later changes, establish a fresh evaluation protocol.

## Saved artifacts and inference

| Artifact | Contents |
| --- | --- |
| `data_audit.json`, `matching_report.csv`, `manifest.csv` | Inclusion/exclusion checks, portable paths, content hashes |
| `splits.csv`, `splits_metadata.json` | City-level partitions/folds and validation metadata |
| `features.npz`, `features_metadata.json` | Ordered CNN features and provenance |
| `baseline_cv.csv`, `cv_results.csv`, `cv_summary.csv`, `selection.json` | Fold scores, alpha selection, locked model hashes |
| `ridge.joblib`, `mean.joblib` | Fitted development-only estimators |
| `cnn_config.json`, `cnn_state.pt` | Exact weight identity, preprocessing, saved encoder weights |
| `metrics.json` | Development mean/std, final metrics, partition counts, baseline comparison |
| `test_predictions_*.csv`, `largest_errors_*.csv` | City ID/name/country, actual, prediction, residual, absolute error |
| `*.png` | Distribution, preprocessing, model diagnostic plots |
| `run.json`, `package_versions.txt` | Settings, source hashes, Git commit, dirty-worktree flag, Python/packages |

After source setup/imports:

```python
from atlus.inference import predict_traffic_index

score = predict_traffic_index(
    "/content/drive/MyDrive/atlus/new_city_roads.png",
    "/content/drive/MyDrive/atlus/outputs/YOUR_RUN_ID",
)
print(score)
```

First training extraction downloads ImageNet weights (~45 MB). Saved `cnn_state.pt` makes later inference independent of that download. Inference alone requires `ridge.joblib`, `cnn_config.json`, `cnn_state.pt`, compatible source/dependencies, and the new image. It needs no CSV, GraphML, or demographics. Load only trusted joblib/model files.

To reload without retraining, start a fresh Colab session, run runtime/source/Drive/settings setup, use the recorded source commit and package versions, then call the function above with the old model directory. Skip dataset, extraction, training, and evaluation cells. The notebook provides a reload example. Predictions on an existing development image are explicitly demonstrations, not unseen-city evaluation.

## Safe reruns and common fixes

| Problem | Fix |
| --- | --- |
| Notebook missing on GitHub | Push the new code, then open the correct branch/ref. |
| Missing dataset path | Mount Drive; check nesting/case. `DATASET_ROOT / 'city_quality/city_traffic.csv'` must exist. |
| Import error / wrong source | Rerun setup/import cells. Check `atlus.__file__` points into the configured clone. Restart if a different source was already imported. |
| torch/torchvision operator errors | Start a clean Colab runtime and keep its paired packages. Requirements intentionally do not replace torch/CUDA. |
| No GPU / out of memory | CPU is automatic; reduce batch size in a new run if necessary. |
| Failed pretrained-weight download | Check internet access and rerun extraction. Complete saved models need no download. |
| Interrupted runtime | Set `RESUME_RUN` to the printed folder and rerun with the same source/settings. Incomplete extraction is recomputed; completed validated artifacts are reused. |
| Stale cache/split warning | Restore original settings/data/source/versions, or start a new run. Do not edit metadata to bypass checks. |
| Checkout has local edits | Preserve edits and choose another ref/checkout. Setup never resets or deletes them. |
| Need newly pushed code | Use its commit SHA as `REPO_REF`; existing managed checkouts intentionally keep their original commit. |
| Blank/corrupt image or ambiguous city | Read the exclusion report; repair a separate data copy or add a reviewed override. Never force a first-name match. |
| Ungrouped geographic overlap | Review `data_audit.json` and edit `metro_groups.csv` before training. |
| pip explicitly asks for restart | Restart and rerun from the top. Normally no restart is required. |

Fresh sessions create separate output folders by default. Rerunning cells in the same session reuses its folder. Changed source/settings require a new run. Final evaluation loads saved results on identical reruns. Do not search seeds/splits for a favorable test score. Cross-device/library numerical differences can remain; retain recorded versions.

## Local execution and checks

Use a dedicated Python environment and a compatible torch/torchvision pair from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/). Colab already supplies this pair. From the repository root:

```powershell
python -m pip install -r requirements-colab.txt
$env:PYTHONPATH = "src"
python -m atlus.run --dataset-root dataset --output-root outputs --audit-only
python -m unittest discover -s tests -v
# Full training only when you choose to run it:
python -m atlus.run --dataset-root dataset --output-root outputs
```

On Linux/macOS prefix commands with `PYTHONPATH=src` instead. `--dataset-root` accepts any matching directory. Other flags: `--seed`, `--image-size`, `--batch-size`, `--test-fraction`, `--cv-folds`, `--resume-run`. Local outputs stay separate from source data. Audit-only needs no PyTorch.

Tests cover homonyms, frame removal/full-network consistency, group isolation, stale splits, feature alignment, development-only fitting, serialization, residuals, and image-only reload. The CNN round-trip check uses a synthetic map and untrained encoder to test mechanics without downloading weights; it skips if torch/torchvision are missing. This is not a pretrained-quality test.

Implementation validation uses the actual dataset audit and small synthetic checks only. No full local or Colab training performance is claimed. Run the notebook for actual model results.

API references: [ResNet18 weights and normalization](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [group cross-validation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html).
