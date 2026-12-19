"""Evaluate frozen synthetic estimators on development street layouts only."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import time
import zipfile

import numpy as np
import torch
from catboost import CatBoostRegressor
from .r4b_data import Panel, digest
from .r4b_train import Model, scale
from .r4b_trees import project
from .r4d_transfer import ROOT, WIDTHS, LOADS, SEEDS, freeze

RET = Path("dataset/outputs/colab-v2/r4c/returned")


def normalizer(x, fit):
    values = np.sign(x) * np.log1p(abs(x))
    train = values[fit].reshape(-1, x.shape[-1])
    mean, sd = train.mean(0), train.std(0).clip(min=1e-4)

    def apply(q):
        return ((np.sign(q) * np.log1p(abs(q)) - mean) / sd).clip(-10, 10)

    np.testing.assert_allclose(apply(x[:1]), scale(x, fit)[:1])
    return apply


def models(panel):
    complete = json.loads((RET / "complete.json").read_bytes())
    if complete["phase"] != "complete" or len(complete["finished"]) != 6:
        raise ValueError("Incomplete screen")
    paths = {}
    networks = []
    for fold in (1, 2, 3):
        fit = panel.split(fold)[0]
        transform = [normalizer(x, fit) for x in (panel.common, panel.local)]
        tree = CatBoostRegressor()
        path = panel.root / f"T{fold}" / "global.cbm"
        paths[path.as_posix()] = digest(path)
        tree.load_model(str(path))
        nets = {}
        for k in "VG":
            task = f"{k}{fold}-71"
            (name,) = [
                n for n in complete["files"] if n.startswith(task + "/") and n.endswith(".pt")
            ]
            path = RET / name
            if digest(path) != complete["files"][name]:
                raise ValueError("Bad mirror")
            paths[path.as_posix()] = digest(path)
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["signature"] != [
                k,
                fold,
                71,
                digest(panel.root / "manifest.json"),
                *[
                    digest(Path(__file__).with_name("r4b_" + s + ".py"))
                    for s in ("models", "train", "data")
                ],
            ]:
                raise ValueError("Model mismatch")
            net = Model(k, panel.common.shape[-1], panel.change.shape[-1])
            net.load_state_dict(state["best"])
            nets[k] = net.eval()
        networks.append((tree, nets, transform))
    folder = ROOT / "full-tree"
    m = json.loads((folder / "manifest.json").read_text())
    path = folder / "global.cbm"
    if (
        m["manifest"] != digest(panel.root / "manifest.json")
        or digest(path) != m["models"]["global"]["sha256"]
    ):
        raise ValueError("Full model mismatch")
    paths[path.as_posix()] = digest(path)
    freeze(ROOT / "model-lock.json", paths)
    full = CatBoostRegressor()
    full.load_model(str(path))
    return networks, full


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


@torch.no_grad()
def predict(data, networks, full, change_width):
    # Two loads are separate owners. Only the standalone output is used.
    common = np.stack([x["common"] for x in data])
    local = np.stack([x["local"] for x in data])
    maps = [
        {
            k: tensor(v)
            if v.dtype.kind == "f" or k == "od"
            else torch.as_tensor(v, dtype=torch.long)
            for k, v in d.items()
            if k not in ("common", "local")
        }
        for d in data
    ]
    offset = np.c_[common[:, :3], np.zeros(2)]

    def tree_score(model):
        return project(model.predict(common, thread_count=1) + offset)[:, [0, 2]]

    out = dict(static=offset[:, [0, 2]], full=tree_score(full))
    folds = defaultdict(list)
    for tree, nets, (global_scale, local_scale) in networks:
        folds["tree"].append(tree_score(tree))
        for k, net in nets.items():
            y, _, _ = net(
                maps,
                tensor(global_scale(common)),
                tensor(local_scale(local)),
                torch.zeros(1, change_width),
                tensor(common[:, :3]),
                tensor(local[:, :, 0]),
                torch.zeros(1, dtype=torch.bool),
            )
            folds[k].append(y[0].numpy()[:, [0, 2]])
    out.update({k: np.mean(v, axis=0) for k, v in folds.items()})
    if any(not np.isfinite(x).all() or (x[:, 0] > x[:, 1] + 1e-6).any() for x in out.values()):
        raise ValueError("Invalid scores")
    return {k: (100 * v).tolist() for k, v in out.items()}


def evaluate(folder, ensemble, width):
    r = json.loads((folder / "record.json").read_text())
    data = []
    for n in LOADS:
        path = folder / f"{n}.npz"
        if digest(path) != r["features"][str(n)]:
            raise ValueError("Feature drift")
        with np.load(path) as z:
            data.append(dict(z))
    preds = predict(data, *ensemble, width)
    expected = Counter((n, s) for n in LOADS for s in SEEDS)
    if Counter((x["load"], x["seed"]) for x in r["cases"]) != expected:
        raise ValueError("Incomplete panel")
    warnings = Counter()
    for x in r["cases"]:
        file = folder / x["file"]
        if digest(file) != x["sha"]:
            raise ValueError("Archive drift")
        with zipfile.ZipFile(file) as z:
            for line in z.read("netconvert.log").decode().splitlines():
                if line.startswith("Warning:"):
                    warnings[
                        "radius"
                        if "turning radius" in line
                        else "angle"
                        if "Found angle" in line
                        else "other"
                    ] += 1
    truth = np.array(
        [[[x["points"], x["completion"]] for x in r["cases"] if x["load"] == n] for n in LOADS]
    )
    result = dict(
        city=r["city"],
        km=r["km"],
        retained=r["retained"],
        arcs=r["arcs"],
        runtime=sum(x["runtime"] for x in r["cases"]),
        warnings=dict(warnings),
        predictions=preds,
        actual=truth.mean(1).tolist(),
        bank_difference=abs(truth[:, 0] - truth[:, 1]).tolist(),
        source=digest(folder / "record.json"),
        model_lock=digest(ROOT / "model-lock.json"),
    )
    freeze(folder / "scores.json", result)
    return result


def summary(rows):
    if not rows:
        return {}
    values = defaultdict(list)
    for r in rows:
        y = np.asarray(r["actual"])
        values[r["city"]].append(
            np.stack(
                [
                    abs(np.asarray(r["predictions"][k]) - y)
                    for k in ("static", "tree", "full", "V", "G")
                ]
            )
        )
    arr = np.stack([np.mean(v, axis=0) for v in values.values()])
    result = dict(
        cities=len(arr),
        windows=len(rows),
        retained_median=float(np.median([r["retained"] for r in rows])),
    )
    for i, k in enumerate(("static", "tree", "full", "V", "G")):
        errors = arr[:, i].mean(1)
        result[k] = dict(
            service=float(errors[:, 0].mean()),
            completion=float(errors[:, 1].mean()),
            by_load=arr[:, i].mean(0).tolist(),
        )
        if k in ("V", "G"):
            gain = arr[:, 1, :, 0].mean(1) - errors[:, 0]
            boot = np.random.default_rng(414).choice(gain, (10000, len(gain))).mean(1)
            result[k]["gain_over_tree_95"] = np.quantile(boot, [0.025, 0.975]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    panel = Panel()
    ensemble = models(panel)
    sources = json.loads((ROOT / "sources.json").read_bytes())
    tasks = [ROOT / r["city"] / str(km) for r in sources if not r["exclude"] for km in WIDTHS]
    while True:
        rows, errors = [], {}
        for folder in tasks:
            if (folder / "record.json").exists():
                path = folder / "scores.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if row["source"] != digest(folder / "record.json") or row[
                        "model_lock"
                    ] != digest(ROOT / "model-lock.json"):
                        raise ValueError("Stale scores")
                else:
                    row = evaluate(folder, ensemble, panel.change.shape[-1])
                rows.append(row)
            elif (folder / "error.json").exists():
                errors[folder.as_posix()] = json.loads((folder / "error.json").read_text())["error"]
        remaining = len(tasks) - len(rows) - len(errors)
        regular = [r for r in rows if not r["runtime"]]
        result = dict(
            planned=len(tasks),
            pending=remaining,
            excluded=errors,
            warning_free=summary([r for r in regular if not r["warnings"]]),
            no_runtime_warnings=summary(regular),
            all_audited=summary(rows),
            sizes={str(km): summary([r for r in regular if r["km"] == km]) for km in WIDTHS},
        )
        tmp = ROOT / "transfer.tmp"
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(ROOT / "transfer.json")
        print("Scored", len(rows), "excluded", len(errors), "pending", remaining, flush=True)
        if not remaining or not args.watch:
            return
        time.sleep(25)


if __name__ == "__main__":
    main()
