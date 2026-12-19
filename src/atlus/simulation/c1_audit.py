"""Historical controls, using only the three archived development folds."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from .p7_data import Panel, sha, decode, encode
from .p7_evaluate import folder, gather
from .c1_sources import save

OUT = Path("dataset/outputs/c1/audit")
FOLDS = (1, 2, 3)


def read(path):
    return json.loads(path.read_bytes())


def store(p, name, f, ids, y, **extra):
    assert np.array_equal(ids, p.split(f)[2])
    if y.shape != (len(ids), 2, 2) or not np.isfinite(y).all():
        raise ValueError("Invalid output")
    save(
        OUT / f"{name}-{f}.json",
        dict(
            panel=p.signature,
            source=sha(Path(__file__)),
            ids=ids.tolist(),
            prediction=y.tolist(),
            **extra,
        ),
    )


def trees(p):
    from catboost import CatBoostRegressor

    for f in FOLDS:
        fit, stop, test = p.split(f)
        base = p.b["B"]
        for name, x, residual in [
            ("geometry", p.x["A"], False),
            ("offset", p.x["A"], True),
            ("static", np.c_[p.x["A"], base], False),
            ("routed", p.x["B"], False),
        ]:
            start = time.monotonic()
            b = base if residual else np.zeros_like(base)
            y = encode(p.y, b)
            model = CatBoostRegressor(
                iterations=1600,
                depth=5,
                learning_rate=0.04,
                l2_leaf_reg=5,
                random_seed=71,
                thread_count=2,
                loss_function="MultiRMSE",
                boosting_type="Plain",
                allow_writing_files=False,
                verbose=False,
            )
            model.fit(x[fit], y[fit], sample_weight=p.weights(fit, True) * len(fit))
            scores = [
                p.score(stop, decode(v, b[stop], p.profile[stop]))
                for v in model.staged_predict(x[stop], eval_period=20, thread_count=2)
            ]
            n = (int(np.argmin(scores)) + 1) * 20
            model.shrink(n)
            raw = model.predict(x[test], thread_count=2)
            store(p, name, f, test, decode(raw, b[test], p.profile[test]), best=n, curve=scores)
            print(f, name, n, round(time.monotonic() - start, 2), flush=True)


def replay(p):
    import torch
    from catboost import CatBoostRegressor
    from .p7_train import predict, Model

    torch.set_num_threads(2)
    for k in "TGL":
        archived = gather(p, k)[0][0]
        for f in FOLDS:
            fit, _, ids = p.split(f)
            path = folder(k, f)
            h = read(path / "history.json")
            with np.load(path / "predictions.npz") as file:
                raw = file["raw"]
            if k == "T":
                data = path / "tree.cbm"
                assert sha(data) == h["files"][data.name]
                v = CatBoostRegressor().load_model(str(data)).predict(p.x["B"][ids], thread_count=2)
            else:
                data = sorted(path.glob("*.pt"))[-1]
                assert sha(data) == data.stem.split("-")[-1]
                st = torch.load(data, map_location="cpu", weights_only=True)["state"]
                assert st["best"] == h["best"] and st["signature"] == h["signature"]
                net = Model(k, "B", p.x["B"][fit])
                net.load_state_dict(st["best_weights"])
                maps = {}
                for i in ids:
                    with np.load(p.paths[i]) as z:
                        maps[i] = {key: z[key] for key in z.files if key not in ("table", "common")}
                v = predict(net, torch.tensor(p.x["B"], dtype=torch.float32), maps, ids, "cpu")[
                    "raw"
                ]
            np.testing.assert_allclose(v, raw, atol=2e-4, rtol=2e-4)
            error = abs(100 * decode(v, p.b["B"][ids], p.profile[ids]) - archived[ids]).max().item()
            store(p, k, f, ids, archived[ids] / 100, replay_max=error, weights=sha(data))
            print(k, f, error, flush=True)


def summarize(p, names, reference):
    ids = np.flatnonzero(p.real)
    target = 100 * np.array([np.mean(p.rows[i]["repeat_y"][2:], 0) for i in ids])
    groups = np.unique(p.group[ids])
    folds = np.array(
        [
            p.rows[ids[np.flatnonzero(p.group[ids] == g)[0]]]["roles"].index("assess") + 1
            for g in groups
        ]
    )
    rng = np.random.default_rng(71071)
    boot = np.column_stack(
        [rng.choice(np.flatnonzero(folds == f), (10000, sum(folds == f))) for f in FOLDS]
    )
    scores = {}
    for name in names:
        pred = np.full_like(p.y, np.nan)
        for f in FOLDS:
            o = read(OUT / f"{name}-{f}.json")
            if o["panel"] != p.signature:
                raise ValueError("Changed panel")
            idx = np.array(o["ids"])
            expected = p.split(f)[2]
            if name in ("direct", "anchored", "legacy"):
                expected = expected[p.profile[expected]]
            np.testing.assert_array_equal(idx, expected)
            pred[idx] = o["prediction"]
        err = abs(100 * pred[ids] - target)
        if not np.isfinite(err).all():
            raise ValueError("Incomplete assessment")
        avg = np.array([err[p.group[ids] == g].mean(0) for g in groups])
        scores[name] = np.c_[avg.mean(1), avg[:, :, 0]]
    result = {}
    for name, values in scores.items():
        diff = scores[reference] - values
        result[name] = dict(
            mae=values.mean(0).tolist(),
            gain=diff.mean(0).tolist(),
            interval=np.percentile(diff[boot].mean(1), [2.5, 97.5], axis=0).T.tolist(),
            fold_gain=[diff[folds == f, 0].mean().item() for f in FOLDS],
            cities=dict(zip(map(str, groups), values.tolist())),
        )
        print(
            name,
            values.mean(0).round(3),
            diff.mean(0).round(3),
            np.round(result[name]["interval"][0], 3),
        )
    save(
        OUT / (reference + "-summary.json"),
        dict(
            reference=reference, columns=["service", "completion", "light", "heavy"], results=result
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("replay", "trees", "summary"))
    cli.add_argument("names", nargs="*")
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    p = Panel()
    if args.action == "summary":
        summarize(p, args.names, args.names[0])
    else:
        {"replay": replay, "trees": trees}[args.action](p)
