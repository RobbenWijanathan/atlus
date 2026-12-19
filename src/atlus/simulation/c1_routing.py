"""One versioned free-flow recipe for training and drawing-only scoring."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from .c1_graphs import ROOT, paths, read_graph, save, d
from .r4_phase4_probe import static, SEEDS, N
from .r4_demand import sample
from .policy_v2 import realize, layout

CACHE = ROOT / "ann" / "free-flow"


def recipe():
    modules = ("c1_routing", "r4_phase4_probe", "r4_score", "r4_demand", "routing_v2",
               "policy_v2", "graph_v2")
    return dict(seeds=list(SEEDS), requests=N, policy="PFA", radius=500,
                files={m:d.sha(Path(__file__).with_name(m+".py")) for m in modules})


def estimate(graph, domain, pattern):
    mask = realize(graph, "PFA").movement_mask
    layout.cache_clear()
    banks = []
    for seed in SEEDS:
        requests = sample(domain, pattern, seed, N)
        service, distance, _ = static(graph, mask, requests)
        banks.append([float(service.mean()), float(100*np.mean(distance > 1e-5))])
    return np.mean(banks, axis=0).tolist()


def compile_prior(item):
    row, version = item
    if row["policy"] != "PFA" or set(row["seeds"]) & set(SEEDS):
        raise ValueError("Policy or probe seed overlap")
    meta = json.loads(paths(row)[0].read_bytes())
    if meta["row"] != row or row["split"] not in ("train", "validation"):
        raise ValueError("Changed or protected drawing")
    path = CACHE / (row["id"]+".json")
    identity = [meta["sha"], row["pattern"], row["area"], version]
    if path.exists():
        entry = json.loads(path.read_bytes())
        if entry["identity"] != identity:
            raise ValueError("Routing recipe or graph changed")
        return entry["values"]
    values = estimate(*read_graph(row, meta), row["pattern"])
    save(path, dict(identity=identity, values=values))
    return values


def calculate(rows):
    CACHE.mkdir(exist_ok=True, parents=True)
    version = recipe()
    with ProcessPoolExecutor(2) as pool:
        values = list(pool.map(compile_prior, [(r, version) for r in rows]))
    return {r["id"]:v for r,v in zip(rows, values, strict=True)}


if __name__ == "__main__":
    # Verify the promoted branch on the exact historical development snapshot.
    from .c1_adapter import inputs
    job = ROOT/"audit"/"anchor200"
    a = json.loads((job/"assignment.json").read_bytes())
    old = json.loads((Path(a["panel"])/"panel.json").read_bytes())["anchor"]["values"]
    actual = calculate([r for r,_ in inputs(Path(a["snapshot"]))[0]])
    if actual != old:
        raise ValueError("Changed free-flow values")
    print("Verified both free-flow estimates on",len(actual),"drawings")
