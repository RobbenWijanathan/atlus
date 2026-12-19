"""Standalone first-block trainer. Embedded verbatim in notebook 04."""

import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
import torch
from torch import nn


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(d):
    if (
        len(set(d["city"])) != 75
        or len(d["city"]) != 75
        or len(set(d["graph_hash"])) != 75
        or not np.array_equal(np.bincount(d["fold"]), [24, 10, 10, 11, 9, 11])
        or not np.array_equal(d["role"], np.where(d["fold"] == 0, "pilot_train", "development"))
    ):
        raise ValueError("Unexpected maps, roles or folds")
    by_group = set(zip(d["group"], d["fold"]))
    if (
        len(by_group) != 72
        or len(set(d["group"])) != 72
        or len(set(d["group"][d["fold"] == 0])) != 24
    ):
        raise ValueError("Split or missing metro group")
    if (
        not np.array_equal(d["loads"], [1000, 4000])
        or not np.array_equal(d["banks"], np.arange(8101, 8106))
        or not np.array_equal(d["engines"], np.arange(9101, 9111).reshape(5, 2))
    ):
        raise ValueError("Unexpected benchmark")
    for key, limit in [("points", 100), ("backlog", 1)]:
        x = d[key]
        if x.shape != (75, 2, 5, 2) or not np.all((x >= 0) & (x <= limit)):
            raise ValueError("Bad target " + key)
    for k, width in [("summary", 40), ("probe", 2), ("road", 11), ("turn", 7)]:
        sizes = d[k + "_sizes"] if k in ("road", "turn") else np.ones(75, int)
        if (
            sizes.shape != (75,)
            or np.any(sizes <= 0)
            or d[k].shape != (sizes.sum(), width)
            or not np.isfinite(d[k]).all()
            or len(d[k + "_names"]) != width
        ):
            raise ValueError("Bad features " + k)


def weights(groups):
    _, index, count = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / count[index]  # sum is the number of independent groups


def partitions(d):
    for fold in range(1, 6):
        test = np.flatnonzero(d["fold"] == fold)
        train = np.flatnonzero(d["fold"] != fold)
        if set(d["group"][train]) & set(d["group"][test]) or np.any(
            d["role"][test] != "development"
        ):
            raise ValueError("Invalid outer partition")
        yield fold, train, test


def normalize(x, mask):
    fit = x[mask].astype(float)
    mean, sd = fit.mean(0), fit.std(0)
    sd[sd < 1e-6] = 1.0
    return ((x - mean) / sd).astype("f"), dict(mean=mean.tolist(), sd=sd.tolist())


def design_matrix(d, mode):
    if mode == "direct":
        return d["probe"][:, :1]
    if mode == "I0":
        return d["summary"]
    if mode == "I1":
        return np.column_stack((d["summary"], d["probe"]))
    raise ValueError(mode)


def baseline(kind, x, y, w, test):
    m = np.average(y, axis=0, weights=w)
    if kind == "mean":
        return np.tile(m, (len(test), 1))
    if kind == "ridge":
        center = np.average(x, axis=0, weights=w)
        z = x.astype(float) - center
        coef = np.linalg.solve((z.T * w) @ z + 10 * np.eye(z.shape[1]), (z.T * w) @ (y - m))
        return np.clip(m + (test - center) @ coef, 0, 1)
    if kind != "trees":
        raise ValueError(kind)
    return np.column_stack(
        [
            GradientBoostingRegressor(
                n_estimators=60,
                max_depth=2,
                learning_rate=0.05,
                min_samples_leaf=4,
                random_state=41,
            )
            .fit(x, col, sample_weight=w)
            .predict(test)
            for col in y.T
        ]
    ).clip(0, 1)


def encoder(n):
    return nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())


class InboundNet(nn.Module):
    def __init__(self, width, sets):
        super().__init__()
        self.encoders = nn.ModuleDict({"road": encoder(11), "turn": encoder(7)} if sets else {})
        self.head = nn.Sequential(
            nn.Linear(width + 64 * len(self.encoders), 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4),
            nn.Sigmoid(),
        )

    def forward(self, x, bags):
        parts = [x]
        for key, layer in self.encoders.items():
            values, lengths = bags[key]
            h = layer(values)
            for reduction in ("mean", "max"):
                parts.append(torch.segment_reduce(h, reduction, lengths=lengths, unsafe=True))
        return self.head(torch.cat(parts, dim=1))


def set_inputs(d, train, test, device):
    bags = [{}, {}]
    stats = {}
    for k in ("road", "turn"):
        sizes = d[k + "_sizes"]
        mask = np.zeros(len(sizes), bool)
        mask[train] = True
        rowmask = np.repeat(mask, sizes)
        z, stats[k] = normalize(d[k], rowmask)
        for subset, indices, rows in zip(bags, (train, test), (rowmask, ~rowmask)):
            # Both index vectors preserve original map order.
            subset[k] = (
                torch.as_tensor(z[rows], device=device),
                torch.as_tensor(sizes[indices], device=device),
            )
    return bags, stats


def fit_net(x, y, w, train, test, bags, seed, epochs, device, risk_weight):
    torch.manual_seed(seed)
    net = InboundNet(x.shape[1], bool(bags[0])).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    tx, ty, tw = [
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x[train], y[train], w)
    ]
    for epoch in range(epochs):
        optim.zero_grad(set_to_none=True)
        errors = (net(tx, bags[0]) - ty).square()
        loss = (tw * (errors[:, :2] + risk_weight * errors[:, 2:]).mean(1)).sum() / tw.sum()
        loss.backward()
        optim.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.as_tensor(x[test], device=device), bags[1]).cpu().numpy()
    return pred, dict(
        weights={k: v.detach().cpu() for k, v in net.state_dict().items()},
        width=x.shape[1],
        sets=bool(bags[0]),
        seed=seed,
        epochs=epochs,
        params=sum(p.numel() for p in net.parameters()),
        last_train_loss=loss.item(),
    )


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(d, predictions, out):
    records, metrics, reliability = [], [], []
    ids = np.flatnonzero(d["fold"] > 0)
    groups = d["group"][ids]
    w = weights(groups)

    def avg(x):
        return float(np.average(x, weights=w))

    def ranks(x):
        return ((x[:, None] > x).astype(float) + 0.5 * (x[:, None] == x)).sum(1)

    for model, p in predictions.items():
        if not np.all((p[ids] >= 0) & (p[ids] <= 1)):
            raise ValueError("Missing predictions for " + model)
        for j, n in enumerate(d["loads"]):
            scores = d["points"][ids, j].mean((1, 2))
            events = d["backlog"][ids, j] >= 0.1
            freq = events.mean((1, 2))
            mu, prob = p[ids, j] * 100, p[ids, j + 2]
            err = mu - scores
            brier = ((events - prob[:, None, None]) ** 2).mean((1, 2))
            a, b = ranks(mu), ranks(scores)
            a, b = a - avg(a), b - avg(b)
            denom = np.sqrt(avg(a * a) * avg(b * b))
            tail = np.argsort(-np.abs(err))
            mass = np.minimum(w[tail], np.maximum(0, 0.1 * w.sum() - np.cumsum(w[tail]) + w[tail]))
            metrics.append(
                dict(
                    model=model,
                    load=n,
                    maps=len(ids),
                    groups=len(set(groups)),
                    rmse=np.sqrt(avg(err**2)),
                    mae=avg(abs(err)),
                    bias=avg(err),
                    worst_decile=np.average(abs(err[tail]), weights=mass),
                    rank_corr=avg(a * b) / denom if denom else "",
                    brier=avg(brier),
                    rate_mae=avg(abs(prob - freq)),
                    maps_any_event=int((freq > 0).sum()),
                    maps_any_nonevent=int((freq < 1).sum()),
                )
            )
            for k, i in enumerate(ids):
                records.append(
                    dict(
                        model=model,
                        city=d["city"][i],
                        group=groups[k],
                        fold=d["fold"][i],
                        load=n,
                        actual=scores[k],
                        predicted=mu[k],
                        event_rate=freq[k],
                        predicted_risk=prob[k],
                        brier=brier[k],
                    )
                )
            bins = np.minimum((prob * 5).astype(int), 4)
            for k in np.unique(bins):
                mask = bins == k
                reliability.append(
                    dict(
                        model=model,
                        load=n,
                        lower=k / 5,
                        maps=int(mask.sum()),
                        groups=len(set(groups[mask])),
                        predicted=np.average(prob[mask], weights=w[mask]),
                        observed=np.average(freq[mask], weights=w[mask]),
                    )
                )
    save_csv(out / "oof.csv", records)
    save_csv(out / "metrics.csv", metrics)
    save_csv(out / "risk_bins.csv", reliability)
    return metrics


def experiment(path, expected_sha, out, epochs=100, seeds=(71, 72, 73), risk_weight=0.1):
    if digest(path) != expected_sha:
        raise ValueError("Unexpected bundle digest")
    if epochs < 1 or not seeds or len(set(seeds)) != len(seeds) or risk_weight not in (0.1, 1.0):
        raise ValueError("Invalid training configuration")
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    validate(d)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    config = dict(
        sha256=expected_sha,
        split=d["split"].item(),
        device=device,
        epochs=epochs,
        seeds=list(seeds),
        risk_weight=risk_weight,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        fields={k: d[k].tolist() for k in d if k.endswith("_names")},
    )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    meta = out / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError("Use a new output folder for a different experiment")
    meta.write_text(json.dumps(config, indent=2))
    y = np.column_stack((d["points"].mean((2, 3)) / 100, (d["backlog"] >= 0.1).mean((2, 3))))
    predictions = {}
    runlog = []
    for fold, train, test in partitions(d):
        w = weights(d["group"][train])
        done = out / f"fold{fold}.json"
        if not done.exists():
            rows, log = {}, []
            for mode in ("direct", "I0", "I1"):
                x, norm = normalize(design_matrix(d, mode), train)
                for kind in ("mean", "ridge") if mode == "direct" else ("ridge", "trees"):
                    name = "B0_mean" if kind == "mean" else kind + "_" + mode
                    t = time.perf_counter()
                    rows[name] = baseline(kind, x[train], y[train], w, x[test]).tolist()
                    log.append(
                        dict(
                            fold=fold,
                            model=name,
                            seed="",
                            seconds=time.perf_counter() - t,
                            params="",
                            last_train_loss="",
                            gpu_peak_bytes="",
                        )
                    )
            for model in ("A1", "A2"):
                bags, stats = (
                    set_inputs(d, train, test, device) if model == "A2" else (({}, {}), {})
                )
                for mode in ("I0", "I1"):
                    x, norm = normalize(design_matrix(d, mode), train)
                    name = model + "_" + mode
                    reps = []
                    for seed in seeds:
                        if device == "cuda":
                            torch.cuda.reset_peak_memory_stats()
                        t = time.perf_counter()
                        yh, ck = fit_net(
                            x, y, w, train, test, bags, seed, epochs, device, risk_weight
                        )
                        if not np.isfinite(yh).all():
                            raise ValueError("Nonfinite prediction")
                        torch.save(
                            dict(
                                **ck,
                                config=config,
                                fold=fold,
                                mode=mode,
                                transforms=dict(summary=norm, **stats),
                            ),
                            out / f"{name}_fold{fold}_seed{seed}.pt",
                        )
                        log.append(
                            dict(
                                fold=fold,
                                model=name,
                                seed=seed,
                                seconds=time.perf_counter() - t,
                                params=ck["params"],
                                last_train_loss=ck["last_train_loss"],
                                gpu_peak_bytes=torch.cuda.max_memory_allocated()
                                if device == "cuda"
                                else "",
                            )
                        )
                        reps.append(yh)
                        rows[f"{name}_seed{seed}"] = yh.tolist()
                    rows[name] = np.mean(reps, axis=0).tolist()
            temp = done.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(rows=rows, log=log), allow_nan=False))
            temp.replace(done)
        saved = json.loads(done.read_text())
        runlog.extend(saved["log"])
        for name, values in saved["rows"].items():
            predictions.setdefault(name, np.full((len(y), 4), np.nan))[test] = values
        print("Completed fold", fold, flush=True)
    save_csv(out / "training.csv", runlog)
    return evaluate(d, predictions, out)
