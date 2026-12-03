# Atlus: Traffic Index from city road graphs

The main research question is whether a city's **main-road network graph** can predict its original numeric **Traffic Index**. Population context is prepared separately for optional comparisons; the primary graph-only dataset keeps every valid graph/target pair.

## Data layout

| Path | Purpose |
| --- | --- |
| `dataset/roads/` | Existing cropped, directed city road GraphML files |
| `dataset/traffic_index.csv` | Original city labels, Traffic Index values, and relative graph paths |
| `dataset/raw/` | The three source CSVs, preserved byte-for-byte |
| `dataset/processed/city_manifest.csv` | One row per graph, with stable city ID, target, grouping and matching metadata |
| `dataset/processed/context_features.csv` | Explicit complete-case context cohort: city ID and two numeric predictors |
| `dataset/processed/ghs_urban.csv` | Cleaned GHSL urban-centre lookup, values and quality flags |
| `dataset/processed/worldcities.csv` | Cleaned location/administrative lookup, without population estimates |
| `dataset/processed/city_quality_of_life.csv` | Three economic covariates retained separately for possible later research |
| `dataset/processed/reports/` | Audit, column decisions, candidates, review cases, shared centres and split conflicts |

Datasets, model artifacts, caches and generated outputs are ignored by Git. Put the same dataset structure on Drive at `/content/drive/MyDrive/atlus/dataset` when using Colab. The source code stays in GitHub.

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

In Colab, set `root = Path("/content/drive/MyDrive/atlus/dataset")` after mounting Drive and importing the GitHub source. Prepared tables are data integration inputs; this update does not introduce a trained GNN.

## Local viewer and checks

```powershell
python import_graph_visualize_test/view_graph.py
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p test_prepare_data.py -v
python -m unittest discover -s tests -p test_graph_dataset.py -v
```

The viewer opens Jakarta and has an **Open GraphML** button, pan/zoom controls and image export. Reusable road normalization/cropping stays in `src/atlus/graph_cleaning.py`; all current tabular preparation lives in `src/atlus/prepare_data.py`.

The `notebook/` folder is reserved for the new graph-only experiment. Earlier image and CNN notebooks, their supporting source, and the old guide have been removed. Data preparation and the local GraphML viewer work now; **there is no trained GNN or graph-only prediction notebook yet**. Historical local audit/split records remain in ignored `outputs/archive/` for reference. The archived splits come from an earlier experiment and are not a fresh test set.

Source definitions: [GHSL UCDB R2024A](https://human-settlement.emergency.copernicus.eu/ghs_ucdb_2024.php), [Numbeo quality-of-life methodology](https://www.numbeo.com/quality-of-life/indices_explained.jsp), [Simplemaps worldcities fields](https://simplemaps.com/data/world-cities).
