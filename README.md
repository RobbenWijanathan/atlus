# Atlus

Predict passenger-car service from road layouts and travel demand, then compare neural networks and tree models with microscopic traffic simulation.

![C1 development service MAE in points, lower is better. Numerical ANN 2.13, directed GNN 2.40, CNN 2.54, CatBoost 2.89, routing alone 5.93.](assets/development-error.png)

**Main result:** the numerical neural network achieves **2.13-point mean absolute error**, versus **5.93** for static routing, on real-layout development groups.

## Problem

A road drawing cannot specify where people live or how much they travel. Atlus fixes travel demand to compare layouts and tests whether learned models can approximate simulator scores before running a full simulation for every prediction.

## How it works

```mermaid
flowchart LR
    A["Real or synthetic road layout"] --> B["Directed graph + travel scenario"]
    B --> C["SUMO simulation"]
    B --> D["Geometry + static routing"]
    C -->|Training targets| E["ANN / CNN / GNN / CatBoost"]
    D --> E
    E --> F["Predicted service + completion"]
    C --> G["Grouped evaluation + paired road edits"]
    F --> G
```

Service rewards timely arrivals; completion measures arrivals by the cutoff. Unreachable and unfinished requests stay in the denominator.

## Results

![Service MAE on four whole-city footprints. Mixed-training numerical ANN errors are 1.92 points under light demand and 10.94 under heavy demand; routing errors are 5.26 and 28.24.](assets/whole-city-error.png)

**Takeaway:** whole-city errors rise sharply under heavy demand.

| Evaluation | Recorded result |
|---|---|
| Published traffic index, 342 cities | ExtraTrees MAE **33.14**, median **38.32** index points |
| Simulated service, real-layout development | Real-trained numerical ANN MAE **2.13** service points; **3.54** completion percentage points |
| Four whole-city footprints | Mixed-training numerical ANN service MAE **6.43** points |

**Takeaway:** these are different targets and populations, so their error scales are not interchangeable. [Evidence and full results](docs/project-guide.md).

## Quickstart

With Git and Docker running Linux containers:

```sh
git clone https://github.com/RobbenWijanathan/atlus.git
cd atlus/atlus-web
docker compose up --build
```

Open [localhost:8765](http://localhost:8765) to compare models with SUMO or generate layouts. Models and maps are bundled; [Offline mode](atlus-web/Atlus%20Offline.html) shows recorded comparisons without installation. [Setup details](atlus-web/README.md).

Audit archived counts, report arithmetic and research figures from the repository root with Python 3.14, without extra packages:

```sh
python tools/reproduce.py
```

## Structure and stack

[Web demo](atlus-web/), [modeling code](src/atlus/), [notebooks](notebook/), [data](dataset/README.md), [tests](tests/), and [chart generator](tools/readme_charts.py).

Python, PyTorch, scikit-learn, CatBoost, NetworkX, SUMO, JavaScript Canvas, and Docker.

## Limitations and next steps

Validation informed model selection; four whole cities provide limited scale coverage. All learned systems missed a simulated closure benefit in Chișinău, so accurate scores do not establish reliable road-edit recommendations or field accuracy.

Next steps are independent city evaluation, more whole-city repeats, and explicit comparison of training on paired road changes. [Methodology and reproduction limits](docs/implementation.md).
