"""Transfer the two historical free-flow estimates to arbitrary C1 domains, without SUMO."""

from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
from .c1_audit import Path, OUT, read, save, sha
from .c1_graphs import ROOT, read_graph, paths
from .c1_watch import arrays
from .c1_compare import slices, summarize
from .r4_phase4_probe import static, SEEDS, N
from .r4_demand import sample
from .policy_v2 import realize, layout

CACHE = OUT / "routes"


def probes(r):
    start = time.monotonic()
    meta = read(paths(r)[0])
    path = CACHE / (r["id"] + ".json")
    if r["policy"] != "PFA" or set(r["seeds"]) & set(SEEDS):
        raise ValueError("Scenario or seed overlap")
    identity = [meta["sha"], r["pattern"], r["area"], r["policy"], list(SEEDS), N]
    if path.exists():
        if read(path)["identity"] != identity:
            raise ValueError("Changed drawing")
        return
    g, domain = read_graph(r, meta)
    mask = realize(g, r["policy"]).movement_mask
    layout.cache_clear()
    banks = []
    for seed in SEEDS:
        requests = sample(domain, r["pattern"], seed, N)
        utility, distance, visits = static(g, mask, requests)
        # Count every request, including inaccessible endpoints and missing paths.
        banks.append(
            [
                float(utility.mean()),
                float(100 * np.mean(distance > 1e-5)),
                float(100 * np.mean(distance < 0)),
                float(100 * np.mean(distance == 0)),
            ]
        )
    save(path, dict(identity=identity, banks=banks, seconds=time.monotonic() - start))


def panel():
    a = read(ROOT / "ann/fit-200/assignment.json")
    path = Path(a["panel"]) / "panel.json"
    doc = read(path)
    folder = Path(a["snapshot"])
    if sha(path) != a["digest"] or sha(folder / "manifest.json") != doc["snapshot"]:
        raise ValueError("Snapshot changed")
    for name, h in read(folder / "manifest.json")["files"].items():
        if sha(folder / name) != h:
            raise ValueError(name)
    return folder, doc["records"]


def build():
    folder, rows = panel()
    CACHE.mkdir(exist_ok=True, parents=True)
    plan = {r["id"]: r for r in read(ROOT / "plan.json") if r["split"] in ("train", "validation")}
    items = [plan[r["id"]] for r in rows]
    for a, b in zip(rows, items):
        if any(a[k] != b[k] for k in ("group", "kind", "split", "band", "area")):
            raise ValueError("Split or map changed")
    with ProcessPoolExecutor(2) as pool:
        for i, _ in enumerate(pool.map(probes, sorted(items, key=lambda r: -r["area"]))):
            if i % 25 == 0:
                print(i + 1, flush=True)


def data(rows, folder, split):
    x, y, meta = arrays(folder, split)
    cases = {}
    profiles = []
    for r in rows:
        if r["split"] == split:
            record = read(CACHE / (r["id"] + ".json"))
            if record["identity"][0] != read(paths(r)[0])["sha"]:
                raise ValueError("Changed cache")
            for level, _, s, c in r["targets"]:
                if level in (0, 4):
                    cases[r["id"], level] = (r["group"], r["kind"], r["band"], s, c)
                    profiles.append(record["banks"])
    assert [(g, k, str(b), str(level)) for (_, level), (g, k, b, _, _) in cases.items()] == meta
    np.testing.assert_allclose(y, [v[-2:] for v in cases.values()])
    return x, y, np.asarray(profiles), cases


def project(values):
    # Project service and completion onto 0 <= service <= completion <= 100.
    return np.where(values[:, 0:1] > values[:, 1:2], values.mean(1, keepdims=True), values).clip(
        0, 100
    )


def fit():
    from collections import Counter
    from catboost import CatBoostRegressor

    folder, rows = panel()
    x, y, pr, train = data(rows, folder, "train")
    u, v, pv, valid = data(rows, folder, "validation")
    base = pr.mean(1)[:, :2]
    prior = pv.mean(1)[:, :2]
    groups = [v[0] for v in train.values()]
    assert not set(groups) & {v[0] for v in valid.values()}
    counts = Counter(groups)
    weights = np.array([1 / counts[g] for g in groups])

    def train_one(a, b, c):
        model = CatBoostRegressor(
            loss_function="MultiRMSE",
            iterations=200,
            depth=5,
            learning_rate=0.05,
            random_seed=71,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(a, b, sample_weight=weights / weights.mean())
        return model.predict(c, thread_count=2)

    control = train_one(x, y, u)
    with np.load(folder / "reference.npz") as z:
        np.testing.assert_allclose(control, z["predicted"], atol=1e-6)
    outputs = dict(
        control=control,
        prior=prior,
        features=train_one(np.c_[x, base], y, np.c_[u, prior]),
        offset=train_one(x, y - base, u) + prior,
        both=train_one(np.c_[x, base], y - base, np.c_[u, prior]) + prior,
    )
    report = {}
    for name, z in outputs.items():
        if not np.isfinite(z).all():
            raise ValueError(name)
        # Match original unconstrained tree readout. Record excursions separately.
        report[name] = {
            k: summarize(items, abs(z - v), abs(control - v)) for k, items in slices(valid).items()
        }
        report[name]["outside"] = int(
            ((z < 0).any(1) | (z > 100).any(1) | (z[:, 0] > z[:, 1])).sum()
        )
        print(name, report[name]["real"], flush=True)
    report["timing_seconds"] = np.percentile(
        [read(CACHE / (r["id"] + ".json"))["seconds"] for r in rows], [50, 95, 100]
    ).tolist()
    report["probe_disagreement"] = {
        k: summarize(items, abs(pv[:, 0, :2] - pv[:, 1, :2])) for k, items in slices(valid).items()
    }
    np.savez(OUT / "transfer.npz", **outputs, actual=v)
    save(OUT / "transfer.json", report)


def bounded():
    folder, rows = panel()
    _, truth, _, valid = data(rows, folder, "validation")
    with np.load(OUT / "transfer.npz") as z:
        np.testing.assert_array_equal(z["actual"], truth)
        predictions = {name: project(z[name]) for name in z.files if name != "actual"}
    error = {name: abs(v - truth) for name, v in predictions.items()}
    result = {}
    for key, v in error.items():
        result[key] = {
            tag: summarize(items, v, error["control"]) for tag, items in slices(valid).items()
        }
    result["both_vs_features"] = {
        tag: summarize(items, error["both"], error["features"])
        for tag, items in slices(valid).items()
    }
    save(OUT / "bounded.json", result)


def paired_models():
    from .c1_compare import load

    folder, rows = panel()
    _, truth, _, valid = data(rows, folder, "validation")
    _, cases, error = load(OUT / "anchor200")
    if cases != valid:
        raise ValueError("Unmatched validation")
    with np.load(OUT / "transfer.npz") as z:
        np.testing.assert_array_equal(z["actual"], truth)
        error["T"] = abs(project(z["both"]) - truth)
        error["prior"] = abs(z["prior"] - truth)
    result = {}
    for before, after in (("G", "T"), ("C", "G"), ("prior", "G"), ("prior", "T")):
        result[before + "_to_" + after] = {
            k: summarize(items, error[after], error[before]) for k, items in slices(valid).items()
        }
    save(OUT / "paired_models.json", result)


if __name__ == "__main__":
    build()
    fit()
    bounded()
    if (OUT / "anchor200/comparison.json").exists():
        paired_models()
