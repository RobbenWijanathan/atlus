# Atlus road network research

How much can a road map tell us about traffic? Atlus first studies prediction of a published city index, then evaluates how well a model can score a directed drawing under standardized demand.

## Run the webapp

For Live mode, start Docker and run the following from the repository root.

```sh
cd atlus-web
docker compose up --build
```

Open [http://localhost:8765](http://localhost:8765). The checkout includes the trained models and maps. See [setup and verification](atlus-web/README.md) or open [Atlus Offline.html](atlus-web/Atlus%20Offline.html) for recorded comparisons without Docker.

## Reading order

1. [Observed traffic and the original 342-city experiments](docs/origins.md) covers regression, classification, country transfer, measured traffic and the corridor pilot.
2. [Simulation methodology and experimental findings](docs/study.md) derives the scoring rule and follows the reliability, model, transfer, congestion and road modification studies through C1.
3. [Numerical results](results/tables.md) contains the comparison tables, including unsuccessful approaches.
4. [Implementation and reproducibility](docs/implementation.md) maps experiments to modules, data requirements and verification commands.

## Principal findings

| Evaluation | Result | Limitation |
|---|---|---|
| Observed city index | ExtraTrees reduced mean absolute error from 38.32 to 33.14 index points on 342 cities | Large underestimation in the upper tail |
| Simulated service on real layouts | The real-trained numerical network achieved 2.13 service MAE and 3.54 completion MAE on C1 development data | Validation informed stopping decisions |
| Four whole urban footprints | The lowest average service error was 6.43 points, rising to 10.94 under heavy demand | Four cities provide limited coverage |
| Road closures | All learned systems missed the direction of a large simulated gain in Chișinău | Reliable intervention ranking remains unresolved |

These results concern different targets and populations. The simulator estimates passenger-car service under specified assumptions. No model in this release is validated for operational traffic decisions.

![Service error by model, training source and workload](results/transfer.svg)

The real-trained numerical ANN had the smallest error on real development groups. The mixed GNN led on synthetic groups. Choosing a model for a road edit requires a separate check of the predicted change. [See paired closures and repeat uncertainty](docs/study.md#7-challenge-the-model-with-whole-cities-and-road-edits).

## Verify the publication

Run `python tools/reproduce.py` from the project root with Python 3.14. It checks archived run counts, request accounting, fold coverage, summary arithmetic and figure consistency using only the standard library. [Reproduction limits and test setup](docs/implementation.md) describe which results require external inputs.

## Repository

| Path | Contents |
|---|---|
| [dataset](dataset/README.md) | City inventory, main-road graphs, processed inputs and experimental manifests |
| [src/atlus](src/atlus) | Graph features, direct prediction and external-data comparisons |
| [Simulation module directory](docs/modules.md) | Graph compilation, routing, simulation, learning and evaluation grouped by study |
| [configs](configs) | Experiment configurations |
| [notebook](notebook) | Interactive experiments |
| [graph_viewer](graph_viewer) | Road graph visualization |
| [tests](tests) | Numerical, data integrity and integration tests |
| [tools](tools) | Training, packaging and recovery utilities |

The [original direct prediction guide](DIRECT_PREDICTION.md) retains the command reference for the initial studies. The repository omits downloaded simulation archives, credentials and fitted weights. See the implementation guide before running an archived experiment.
