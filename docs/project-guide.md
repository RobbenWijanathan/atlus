# Atlus evidence and project guide

The README introduces the current simulator surrogate and local demo. The project
also preserves earlier observed-index and commute-time experiments. The targets,
sample populations and units differ; none of their error values is a percentage
accuracy or a measurement of operational traffic performance.

## Read the research

1. [Origins](origins.md) follows the original 342-city Traffic Index experiments,
   geographic transfer, public traffic measurements and the corridor pilot.
2. [Simulation study](study.md) defines service and completion and follows
   reliability, representation, transfer, congestion and road-edit experiments.
3. [Numerical results](../results/tables.md) preserves successful and unsuccessful
   comparisons, including the full four-model by three-training-source C1 matrix.
4. [Implementation](implementation.md) maps results to code, prerequisites,
   provenance checks and test suites.
5. [Direct prediction guide](../DIRECT_PREDICTION.md) retains the original command
   reference. [Notebook notes](../notebook/README.md) document distinct fold and
   environment protocols for the observed-index and commute-time experiments.

## Where the README numbers come from

| Claim | Committed evidence | Scope |
|---|---|---|
| ExtraTrees 33.14 versus median 38.32 index MAE | Executed outputs in [notebook 02](../notebook/02_graph_features_traffic_index.ipynb), `pooled_oof_mae` 33.136 and 38.323 | 342 cities; observed Traffic Index, not simulated service |
| Numerical ANN 2.13 service MAE and 3.54 completion MAE | [C1 source-transfer table](../results/tables.md#c1-source-transfer), real training and real assessment | Development results; validation informed stopping and design choices |
| Routing alone 5.93 service MAE | `mae.routing` in [benchmark.js](../atlus-web/benchmark.js), averaged over endpoint workloads | Same real development groups as the first README chart |
| Whole-city ANN 1.92 light, 10.94 heavy, 6.43 average | [C1 whole-footprint table](../results/tables.md#c1-whole-footprints), mixed-training numerical ANN | Four whole-city footprints; different population from the development chart |
| Closures remain unreliable | [C1 closure table](../results/tables.md#c1-heavy-load-closures) | Chișinău SUMO effects +4.61 and +24.56; real-trained ANN prediction -1.80; all learned predictions negative |

The first chart reads committed `mae` aggregates, not the app's `errors`
histograms. [benchmark.py](../atlus-web/benchmark.py) documents the distinction:
histograms compare each map to its first SUMO repeat, while benchmark MAE compares
each prediction to the mean of two repeats, averages within geographic groups,
then weights those groups equally. Both endpoint loads have the same map
membership, so averaging their group MAEs gives the two-load result.

The app output contains 89 real validation maps, including districts and two
whole footprints. This is not a count of 89 independent cities. All four learned
models in the first chart use real-layout training; the whole-city chart uses the
mixed-training ANN. The chart generator checks the learned development averages
against the independently stored, rounded publication table before plotting.
These comparisons check agreement between saved outputs, not independent
reproduction of fitting or measurement.

## Rebuild the README charts

From the repository root, use Python 3.14 and Matplotlib:

```sh
python -m pip install matplotlib
python tools/readme_charts.py
```

[The script](../tools/readme_charts.py) reads only committed outputs and writes
[development-error.png](../assets/development-error.png),
[whole-city-error.png](../assets/whole-city-error.png) and their SVG equivalents
under `assets/`. Each chart labels its axes, units, population and source; PNG
metadata and SVG descriptions also retain the interpretation.

The separate publication audit requires only the Python standard library:

```sh
python tools/reproduce.py
```

It checks 342 distinct city IDs, 1,020 paired inbound runs, 616 request ledgers,
178 bases per fold, C1 summary arithmetic and the original research figures and
module index. It does not independently recompute C1 predictions or bootstrap
intervals. See the [implementation guide](implementation.md) for regeneration
and training checks.

## Demo and packaged inputs

[Live setup](../atlus-web/README.md) uses the committed Docker Compose definition,
Linux x86-64 container, CPU inference, and a loopback-only port. The app loads
12 model bundles, representing four model families and three training sources,
and 168 packaged road maps. It supports generating a new drawing and comparing
fresh predictions with SUMO. [Offline HTML](../atlus-web/Atlus%20Offline.html)
shows saved comparisons without starting a server.

The [runtime manifest guide](../atlus-web/runtime/README.md) explains the inference
weights and graph files. Their presence is different from having the full
training archives or optimizer checkpoints. File digests can verify artifact
integrity without proving model accuracy or completing a live inference check.
The README makes no speedup claim from the isolated timings archived in the app.

## Repository map

| Path | Contents |
|---|---|
| [atlus-web](../atlus-web/) | Local demo, recorded comparisons, Docker setup and packaged inference bundles |
| [dataset](../dataset/README.md) | City inventory, major-road graphs, processed inputs and experimental manifests |
| [src/atlus](../src/atlus/) | Graph features, observed-index prediction and simulation models |
| [Simulation module directory](modules.md) | Historical graph, routing, simulation and learning implementations by study |
| [configs](../configs/) | Experiment configurations |
| [notebook](../notebook/) | Interactive experiments and executed outputs where present |
| [graph_viewer](../graph_viewer/) | Road graph visualization |
| [tests](../tests/) | Numerical, data integrity and integration checks |
| [tools](../tools/) | Audits, chart generation, training, packaging and recovery utilities |
| [assets](../assets/) | README charts generated from committed results |

## Limits and evidence still needed

- The C1 estimates are single-seed development comparisons. Validation informed
  stopping and later design decisions; it is not an independent confirmation set.
- Four whole-city footprints cannot establish transfer across cities, scales,
  demand patterns and traffic regimes. The two-point service and completion goal
  remains unmet.
- Generated traffic follows specified passenger-car, access, speed and priority
  assumptions. No field validation establishes real traffic accuracy or reliable
  automatic intervention recommendations.
- Full historical simulation archives, training panels, optimizer checkpoints
  and external measurement editions are not supplied with the demo. They are
  needed to reproduce training and individual simulation labels independently.
- The three simulation notebooks retain code and explanatory text but have no
  executed cell outputs in this checkout. Their external upload requirements are
  documented in the notebook guide. The original eight index/commute notebooks
  do contain executed outputs; their fold protocols are not interchangeable.
- The local Docker engine was unavailable during this README review. Compose
  configuration and the packaged model/map digests were checked, but a fresh
  image build, live inference and the full SUMO installation check were not run.
  Follow the app guide's `check_live.py` procedure on a machine running Docker.

Proposed next experiments are an untouched city confirmation set, more repeated
whole-city scenarios and a matched comparison of models trained directly on
paired road changes. These are next steps, not completed results.
