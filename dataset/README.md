# City road dataset

`numbeo_traffic_index.csv` is the authoritative, unmodified list of **342 supplied cities and all five Numbeo labels**. The current study uses **Time Index (average one-way commute minutes)** as its primary target and Traffic Index as a reference. No online traffic labels are scraped or estimated.

| Path | Contents |
| --- | --- |
| `numbeo_traffic_index.csv` | Original supplied records, including all original survey columns |
| `traffic_index.csv` | All 342 supplied city labels and exact Traffic Index strings, `graph_file`, and stable `city_id`; retains every labeled city even if a file later becomes missing or invalid |
| `city_catalog.csv` | All 342 qualified identities, coordinates, matching evidence, road validation status and last error |
| `roads/<city_id>.graphml` | Directed OSMnx-compatible EPSG:4326 road graphs |
| `raw/legacy_traffic_index.csv` | Byte-for-byte backup of the older 203-row traffic table, made before updating labels |
| `raw/legacy_road_inventory.json` | Original 203 GraphML filenames and SHA-256 hashes |
| `raw/legacy_splits.csv` | Preserved original split assignments for the older 203-city cohort; incompatible with the 342-city cohort |
| `raw/road_graph_backups/` | Original invalid files preserved before any successful replacement |
| `raw/` | Original GHSL, worldcities and quality-of-life source CSVs |
| `reports/road_collection/` | Initial and current coverage, completed cities, missing cities, and failure details |
| `outputs/road_collection/` | Ignored resumable state, validated raw OSM caches, validation cache, receipts, staging and progress log |
| `outputs/road_collection/legacy_processed/` | Verified archive of the previous prepared tables and their original provenance |
| `processed/` | Derived model/context tables; their existing provenance checks reject a stale build after labels or graphs change |

The original Lagos, Nigeria graph is retained. It is outside the new supplied list and does not count toward 342-city coverage. Of the original 203 files, **202 match this list**. Collection added **140** graphs, giving **342/342 valid matching graph/label pairs**, with zero missing cities and zero unresolved road failures. All original 203 graphs remain byte-for-byte unchanged. All 342 supplied Traffic Index values are present. The old table differs from the supplied value in 101 overlapping cities; the source values are used without blending editions or inventing labels.

## Current modeling status

All notebooks 01-08 contain executed 342-city outputs. The prepared manifest contains **334 geographic groups** and 189 cities with separately reviewed population context. Current predictors use road graphs only; missing population context does not remove a city. City IDs, absolute coordinates, demographics, rankings and all Numbeo target columns are excluded from X. Coordinates are used to validate graphs and derive relative GIS measurements. Time Index is joined by stable identity with one-to-one checks; Traffic Index values remain unchanged.

The folder holds **343 GraphML files**: 342 matched cities and preserved Lagos outside the labeled cohort. Current collection reports record 342/342 valid pairs with no missing/invalid roads. These are source-data counts, not evidence that every real road or travel condition was measured.

Experiments 05/07 audited observed lane and speed tags. The eligibility rule requires at least 50% known physical-road-length coverage per city and at least 70% eligible cities per family (240/342). Lanes pass in **188 cities (54.97%)**; speeds pass in **235 (68.71%)**. Both families were skipped before enriched models were trained. This is an availability limitation, not a finding that capacity/speed attributes lack predictive information. Numeric speeds are km/h; mph is converted. Ambiguous or conflicting values remain unknown, and no values are inferred from road class. Known lane-km is a partial observed sum; nominal speed is not observed congestion or travel speed. Thresholds were not relaxed after evaluation.

Current CPU and GPU runs have different package fingerprints and actual fold assignments: 01/02/05/06/07 use protocol B, while 03/04/08 use protocol A. See the [notebook guide](../notebook/README.md) for exact protocol/run IDs. Geographic isolation is checked within each run, but equal city counts and seed values do not guarantee cross-environment identical folds. Compare only compatible saved cohorts, packages and fold manifests; never compare intersections of changed cohorts or treat archived 203-city scores as current estimates.

Generated caches and fitted models stay in `outputs/` and are ignored by Git. The completed notebooks preserve result tables in the repository; full artifact directories remain on Drive. Notebook 07 rebuilds incomplete cache pairs into its own run-local `attribute_cache_recovery/`, logs them in `attributes/cache_recoveries.json`, and leaves shared files untouched. Graph hashes, schema, settings, code and packages are still verified. Do not delete source files or edit prepared fingerprints to repair a cache.

## Urban scope and matching

The existing files use a **10 km half-width box around an urban centre**, approximately 20 km by 20 km. Collection follows `atlus.graph_cleaning.crop_main_roads`: retain nodes inside the geodesic box and retain all remaining components. These are comparable urban-centre samples, not full urban-area boundaries. Some existing graphs cover less than the entire box; those downloads are preserved. Administrative polygons are never used for extraction. Edge shapes can leave the crop between two inside endpoints, following the established node-based convention.

Only `motorway`, `trunk`, `primary`, `secondary`, and their `_link` ramps are requested. Residential, service, tertiary, alleys, paths, and other minor classes are rejected, including mixed class lists containing an excluded class. OSM direction, parallel edges, source geometry and positive lengths in metres are preserved. Missing lanes or speed limits are not inferred.

City IDs use the repository's established `city__optional_state__country` normalization, through `atlus.data.city_identity`. The supplied city label remains unchanged. Names are matched to the local worldcities source using country and any supplied state/province; ambiguous matches are unresolved unless explicitly reviewed. `configs/road_city_matches.csv` records reviewed aliases, duplicate-city decisions, and externally sourced points for Leuven and Pattaya, which are absent from worldcities. Anchorage retains its previously documented urban-centre override instead of its distant municipality centroid. A match never uses candidate row order or fuzzy similarity.

## Run, stop and resume

From the repository root in PowerShell, using the environment with `requirements-graphs.txt` installed:

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONIOENCODING = "utf-8"
python -m atlus.collect_roads --cities-file configs/road_collection_cities.txt
```

Press **Ctrl+C** to stop. Run the same command to resume. Every saved GraphML is rehashed on a new invocation and checked against its city/location and validation rules. Valid files are skipped automatically. A successful graph is published by an atomic rename only after validation; unfinished downloads cannot become valid city outputs. Raw OSM caches let interrupted graph construction resume without downloading again. Successful invalid-file replacements keep the prior file in `raw/road_graph_backups/`. An OS lock prevents two collectors writing the dataset simultaneously and releases automatically on process death.

`configs/road_collection_cities.txt` has one city ID per line. **Comment out a city using `#`** to leave it out of the next download run. Inline comments and full qualified labels such as `Vancouver, WA, United States` also work. This selection affects downloads only: the coverage audit and traffic table always retain all 342 supplied cities. You do not need to comment out successful cities because the validator already skips them.

Optional commands:

```powershell
# No network: refresh the complete 342-city coverage report.
python -m atlus.collect_roads --audit-only

# Small batch, using the same resumable output and caches.
python -m atlus.collect_roads --limit 5

# Optional bounded prefetch: two raw requests, one graph/report writer.
python -m atlus.collect_roads --fetch-workers 2

# Choose a full Overpass interpreter URL; repeat --endpoint for fallback.
python -m atlus.collect_roads --endpoint https://overpass.private.coffee/api/interpreter

# Check collector behavior using synthetic graphs and mocked HTTP.
python -m unittest discover -s tests -p test_collect_roads.py -v
```

Default collection uses the public [dresel regional endpoints](https://wiki.openstreetmap.org/wiki/Overpass_API#Instances_with_data_only_for_a_specific_region), followed by Private.coffee as a fallback. Region-specific endpoints are selected by country, with Russian cities at or east of 45 degrees longitude routed to the Asian service according to observed extract coverage; an explicitly supplied endpoint is used as provided. This routing does not change the city identity or extraction box. Requests run sequentially by default with a five-second pause. `--fetch-workers 2` allows two raw requests at a time while retaining one graph/report writer; an interruption can wait for these bounded in-flight requests to finish caching. `--attempts` (default 4), `--timeout` (180 seconds), `--backoff` (10 seconds, exponential to 60 seconds), and `--max-consecutive-failures` (3) bound retries and stop an unavailable service from consuming the entire queue. Rate-limit and access rejection responses stop retries for that city; resume after resolving the rejection or changing the endpoint. There is no automatic account creation or paid service.

The query downloads a 10.5 km half-width box, including complete selected OSM ways, before simplifying and cropping to 10 km. Raw XML containing error remarks, HTML, empty networks, missing referenced nodes or excluded road classes is rejected and never accepted as a completed city. Collection receipts retain the endpoint, exact query, OSM base timestamp, fetch timestamp and raw/GraphML hashes. Collection dates differ from the preserved legacy files and are not a synchronized historical snapshot.

## Completion and downstream preparation

`reports/road_collection/summary.json` is the current completion authority. It says `complete: true` only when **all 342** supplied records have a finite supplied traffic label and a validated matching road graph. `coverage.csv` lists all records; `completed_cities.csv` lists valid pairs; `missing_cities.csv` lists every missing/invalid pair with the last known failure. Missing files are not silently removed from `traffic_index.csv`. Exit status is nonzero while coverage is incomplete.

`initial_missing_cities.csv` lists the 140 originally missing city files. `osmnx_load_checks.csv` and `osmnx_compatibility.json` record the independent successful load of all 342 graphs through OSMnx. `original_preservation.json` records original-file checksum checks and exact source-label agreement.

The graph audit checks complete XML, directed topology, every node coordinate, edge endpoint references, positive finite lengths, strict highway classes, city/country/state identity, EPSG:4326, the existing crop convention and proximity to the qualified urban point. A structural audit cannot prove that OSM maps every real road or that a centre crop exactly matches Numbeo's survey boundary. Complete road/traffic coverage does not imply every city has reviewed GHSL population context; that optional matching remains separate and conservative.

The prepared tables are already current. After reviewing an intentional change to labels, graphs or matching configuration, refresh derived tables explicitly:

```powershell
python -m atlus.prepare_data --dataset-root dataset --rebuild
```

The prepared tables have been rebuilt for all 342 cities (334 current geographic groups); 189 cities have separately reviewed complete population context. The archived 203-city model results used older labels/cohort; the checked-in notebooks also contain the completed current 342-city experiments. The original 203-city split assignments are preserved byte-for-byte in `raw/legacy_splits.csv`. The existing preparation check correctly rejects those assignments for a different city set; no replacement assignments are invented during collection. A refreshed dataset must not be presented as the same historical experiment or evaluated with incompatible saved caches or splits. Source fingerprints already prevent silent reuse. No model is trained as part of road collection.

Road source: [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. Leuven point: [GeoNames 2792483](https://www.geonames.org/2792483/leuven.html). Pattaya point: [GeoNames 1614295](https://www.geonames.org/1614295/pattaya.html). Anchorage's original point evidence is recorded in both the graph metadata and the reviewed match configuration.
