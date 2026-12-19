"""C1 deadline checkpoints and a fixed CPU reference, no test-label access."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import time
import numpy as np
from .c1_checkpoint import report, ROOT, save, d, FREEZE
from .c1_queue import free_gb

MILESTONES = (100, 200, 400, 600)


def eligible(info):
    ready = info["paired_by_source"]
    total = lambda split: sum(n for name, n in ready.items() if name.startswith(split + "_"))
    if (
        not ready.get("train_full")
        or not ready.get("validation_full")
        or total("validation") < 20
        or any(len(b) < 5 or max(b) < 4 for b in info["ready_bands"].values())
    ):
        return 0
    return max([n for n in MILESTONES if total("train") >= n], default=0)


def arrays(folder, split):
    def rows(name):
        with (folder / name).open(encoding="utf8", newline="") as stream:
            return list(csv.DictReader(stream))

    meta = {r["id"]: r for r in rows("coverage.csv") if r["split"] == split}
    features = []
    labels = []
    info = []
    for row in rows(split + "_labels.csv"):
        if row["level"] not in ("0", "4"):
            continue
        r = meta[row["id"]]
        # Fixed simple predictor, no group, IDs, outcomes, split or simulated demand as inputs.
        features.append(
            [float(r[k]) for k in ("km", "area", "arcs", "nodes")]
            + [float(row["offered"])]
            + [float(r["pattern"] == k) for k in ("local", "cross", "inbound", "distributed")]
        )
        labels.append([float(row["score"]), float(row["completion"])])
        info.append((r["group"], r["kind"], r["band"], row["level"]))
    return np.array(features), np.array(labels), info


def group_mean(values, keys):
    groups = defaultdict(list)
    for key, x in zip(keys, values):
        groups[key[0]].append(x)
    return np.mean([np.mean(v, axis=0) for v in groups.values()], axis=0)


def evaluate(folder):
    from catboost import CatBoostRegressor

    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, sha in manifest["files"].items():
        if d.sha(folder / name) != sha:
            raise ValueError("Snapshot drift")
    x, y, fit = arrays(folder, "train")
    u, v, valid = arrays(folder, "validation")
    if {k[0] for k in fit} & {k[0] for k in valid}:
        raise ValueError("Group leakage")
    from collections import Counter

    counts = Counter(k[0] for k in fit)
    weights = np.array([1 / counts[k[0]] for k in fit])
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
    start = time.monotonic()
    model.fit(x, y, sample_weight=weights / weights.mean())
    train = time.monotonic() - start
    start = time.monotonic()
    pred = model.predict(u, thread_count=2)
    infer = time.monotonic() - start
    model.save_model(str(folder / "reference.cbm"))
    np.savez(folder / "reference.npz", actual=v, predicted=pred)
    slices = defaultdict(list)
    for j, (g, k, b, l) in enumerate(valid):
        for name in ("overall", k, k + "_band" + b, k + "_level" + l):
            slices[name].append(j)
    results = {}
    for name, idx in slices.items():
        keys = [valid[j] for j in idx]
        err = abs(pred[idx] - v[idx])
        values = np.column_stack([err, err[:, 0] ** 2, err[:, 0] <= 2, err[:, 0] <= 5])
        a, b, c, e, f = map(float, group_mean(values, keys))
        results[name] = dict(
            groups=len({k[0] for k in keys}),
            rows=len(idx),
            service_mae=a,
            completion_mae=b,
            rmse=c**0.5,
            within2=e,
            within5=f,
        )
    save(
        folder / "reference.json",
        dict(
            snapshot=d.sha(folder / "manifest.json"),
            fit_seconds=train,
            predict_seconds=infer,
            train_rows=len(x),
            validation_rows=len(u),
            metrics=results,
        ),
    )


def watch():
    start = time.time()
    last = 0
    milestones = set()
    for p in ROOT.glob("snapshots/*/reference.json"):
        milestones.add(eligible(json.loads((p.parent / "manifest.json").read_bytes())))
    while True:
        state = json.loads((ROOT / "progress.json").read_bytes())
        now = time.time()
        stop = (
            not state["active"] and (state["paused"] or not state["pending_graphs"])
        ) or now > FREEZE + 3600
        if stop or (free_gb() > 2 and (now - last >= 1800 or now >= FREEZE > last)):
            info = report(True)
            folder = Path(info["snapshot"])
            n = eligible(info)
            if n and n not in milestones and now < FREEZE and free_gb() > 3:
                evaluate(folder)
                milestones.add(n)
            last = now
            print(now, folder, info["covered_runs"], n, flush=True)
        if stop:
            return
        if now - start > 60 and now - state["updated"] > 900:
            raise RuntimeError("Stale SUMO supervisor heartbeat")
        time.sleep(60)


if __name__ == "__main__":
    import msvcrt

    with (ROOT / "watch.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        watch()
