"""Common validation bank, after source-specific checkpoint selection."""

from collections import defaultdict
import numpy as np
from .c1_protocol import context, source, weights
from .c1_compare import summarize
from .c1_release import read, save, Path, d, check_task


def cases(rows, split="validation"):
    return [
        (i, level, y, c)
        for i, r in enumerate(rows)
        if r["split"] == split
        for level, _, y, c in r["targets"]
    ]


def report(rows, pred):
    expected = cases(rows)
    np.testing.assert_allclose(pred[:, :4], expected, atol=1e-5)
    if (
        pred.shape != (len(expected), 6)
        or not np.isfinite(pred).all()
        or np.any(pred[:, 4] < 0)
        or np.any(pred[:, 4] > pred[:, 5])
        or np.any(pred[:, 5] > 100)
    ):
        raise ValueError("Invalid prediction bank")
    error = abs(pred[:, 4:] - pred[:, 2:4])
    groups = defaultdict(list)
    for j, (i, l, _, _) in enumerate(expected):
        r = rows[i]
        origin = source(r)
        tags = {f"level{l}", f"{origin}_level{l}", f"{r['kind']}_level{l}"}
        if l in (0, 4):
            tags.update(
                [
                    "mixed",
                    origin,
                    r["kind"],
                    f"{r['kind']}_band{r['band']}",
                    f"{origin}_pattern{r['pattern']}",
                ]
            )
        for tag in tags:
            groups[tag].append((j, r["group"]))
    result = {tag: summarize(items, error) for tag, items in groups.items()}
    if not {"real", "synthetic", "mixed"} <= set(result):
        raise ValueError("Incomplete assessment")
    result["balanced_mixed"] = {
        k: (result["real"][k] + result["synthetic"][k]) / 2 for k in ("service", "completion")
    }
    return result


def table(data, split):
    ids = data.splits[split]
    records = [data.rows[i] for i in ids]
    x, y, b, w = [], [], [], []
    for i, mass in zip(ids, weights(records, False), strict=True):
        r = data.rows[i]
        for _, n, s, c in r["targets"]:
            x.append([*context(r["area"], n, r["pattern"]), *data.maps[i]["geometry"]])
            y.append([s, c])
            b.append(data.base[i].numpy() * 100)
            w.append(mass / len(r["targets"]))
    return tuple(map(np.asarray, (x, y, b, w)))


def tree_predict(model, x, b):
    # Same scalar input set as the learned numerical control. Project like the historical tree.
    raw = b + model.predict(x, thread_count=2)
    return np.where(raw[:, 0:1] > raw[:, 1:2], raw.mean(1, keepdims=True), raw).clip(0, 100)


def tree(folder, train, full, task):
    from catboost import CatBoostRegressor

    x, y, b, w = table(train, "train")
    if read(Path(task["panel"]) / "panel.json")["weighting"] == "balanced":
        w = np.array(
            [
                train.weights[i] / len(train.rows[i]["targets"])
                for i in train.splits["train"]
                for _ in train.rows[i]["targets"]
            ]
        )
    model = CatBoostRegressor(
        iterations=200,
        depth=5,
        learning_rate=0.05,
        loss_function="MultiRMSE",
        random_seed=task["seed"],
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x, y - b, sample_weight=w / w.mean())
    file = folder / "tree.cbm"
    model.save_model(str(file))
    u, _, v, _ = table(full, "validation")
    z = tree_predict(model, u, v)
    np.testing.assert_allclose(z, tree_predict(CatBoostRegressor().load_model(str(file)), u, v))
    return np.column_stack((cases(full.rows), z)), dict(
        weights=str(file), sha=d.sha(file), trees=200
    )


def selected(panel, kind, seed, folder):
    import torch
    from .c1_train import latest, signature

    file = latest(folder)
    if file is None:
        raise ValueError("Missing checkpoint")
    state = torch.load(file, map_location="cpu", weights_only=True)
    h = read(folder / "history.json")
    if (
        not state["done"]
        or state["signature"] != signature(panel, kind, seed) + [False]
        or h["signature"] != state["signature"]
        or h["selected"] != state["selected"]
        or h["predictions"] != d.sha(folder / "predictions.npz")
    ):
        raise ValueError("Checkpoint or prediction drift")
    return state, file


def verify(folder, weights_dir=None):
    import torch
    from .c1_protocol import Dataset, network
    from .c1_train import evaluate

    torch.set_num_threads(2)
    task = check_task(folder)
    kind = task["kind"]
    panel = Path(task["panel"])
    full = Dataset(task["evaluation"])
    if kind == "T":
        values, info = tree(folder, Dataset(panel), full, task)
    else:
        state, file = selected(panel, kind, task["seed"], weights_dir)
        model = network(kind)
        model.load_state_dict(state["weights"])
        _, values = evaluate(model, full, "cpu")
        saved = np.load(weights_dir / "predictions.npz")["values"]
        rows = read(panel / "panel.json")["records"]
        idx = [
            j
            for j, (i, _) in enumerate(values[:, :2])
            if task["arm"] in ("mixed", source(full.rows[int(i)]))
        ]

        def keys(data, meta):
            return [(meta[int(i)]["id"], int(l)) for i, l in data[:, :2]]

        if keys(saved, rows) != keys(values[idx], full.rows):
            raise ValueError("Selection and assessment keys differ")
        np.testing.assert_allclose(saved[:, 2:], values[idx, 2:], rtol=1e-4, atol=0.001)
        info = dict(
            weights=str(file),
            sha=d.sha(file),
            epoch=state["epoch"],
            selected=state["selected"],
            lineage=state.get("lineage"),
            max_replay=float(abs(saved[:, 2:] - values[idx, 2:]).max()),
        )
    metrics = report(full.rows, values)
    out = folder / "assessment.npz"
    np.savez(out, values=values)
    priors = read(Path(task["evaluation"]) / "panel.json")["anchor"]["values"]
    baseline = np.array([[*v, *priors[full.rows[v[0]]["id"]]] for v in cases(full.rows)])
    save(
        folder / "result.json",
        dict(
            task=d.sha(folder / "task.json"),
            model=info,
            bank=d.sha(out),
            metrics=metrics,
            routing=report(full.rows, baseline),
        ),
    )
    print(folder, metrics["real"], flush=True)


def verified(folder):
    check_task(folder)
    result = read(folder / "result.json")
    m = result["model"]
    if (
        result["task"] != d.sha(folder / "task.json")
        or m["sha"] != d.sha(Path(m["weights"]))
        or result["bank"] != d.sha(folder / "assessment.npz")
    ):
        raise ValueError("Verified result changed")
    return result


def practical_reference(doc):
    """Frozen secondary tree. Never use these predictions to select a checkpoint."""
    from .c1_audit_routes import panel, data, OUT, project
    from .c1_compare import slices

    snapshot, rows = panel()
    if rows != doc["records"] or d.sha(snapshot / "manifest.json") != doc["snapshot"]:
        raise ValueError("Historical reference uses a different release")
    _, truth, _, valid = data(rows, snapshot, "validation")
    file = OUT / "transfer.npz"
    with np.load(file) as z:
        np.testing.assert_array_equal(z["actual"], truth)
        error = abs(project(z["both"]) - truth)
    return d.sha(file), slices(valid), error


def compare(jobs, dest):
    ref = None
    outputs = {}
    errors = {}
    for (arm, kind), folder in jobs.items():
        obj = verified(folder)
        task = read(folder / "task.json")
        data = np.load(folder / "assessment.npz")["values"]
        if ref is None:
            ref = data[:, :4]
            signature = task["evaluation_sha"]
            doc = read(Path(task["evaluation"]) / "panel.json")
            rows = doc["records"]
        np.testing.assert_array_equal(data[:, :2], ref[:, :2])
        np.testing.assert_allclose(data[:, 2:4], ref[:, 2:4], atol=1e-5)
        if task["evaluation_sha"] != signature or (task["arm"], task["kind"]) != (arm, kind):
            raise ValueError("Different assessment panel or model")
        key = arm + "-" + kind
        outputs[key] = obj["metrics"]
        errors[key] = abs(data[:, 4:] - data[:, 2:4])
    pairs = {}
    for key, err in errors.items():
        arm, kind = key.split("-")
        for baseline in (arm + "-N", arm + "-T", arm + "-C", "real-" + kind, "synthetic-" + kind):
            if baseline == key or baseline not in errors:
                continue
            if baseline.split("-")[0] == arm and "NTCG".index(baseline[-1]) > "NTCG".index(kind):
                continue
            if baseline.split("-")[0] != arm and arm != "mixed":
                continue
            for domain in ("real", "synthetic"):
                items = [
                    (j, rows[int(i)]["group"])
                    for j, (i, l, *_) in enumerate(ref)
                    if l in (0, 4) and source(rows[int(i)]) == domain
                ]
                pairs[f"{baseline}_to_{key}_on_{domain}"] = summarize(items, err, errors[baseline])
    result = dict(panel=signature, results=outputs, paired=pairs, routing=obj["routing"])
    if doc["track"] == "promoted" and doc["milestone"] == 200:
        digest, buckets, prior = practical_reference(doc)
        endpoint = np.isin(ref[:, 1], [0, 4])
        result["practical_tree"] = dict(
            digest=digest,
            comparisons={
                k: {tag: summarize(items, err[endpoint], prior) for tag, items in buckets.items()}
                for k, err in errors.items()
            },
        )
    save(dest, result)
