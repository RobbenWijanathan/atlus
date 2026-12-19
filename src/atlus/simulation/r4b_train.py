"""Fold-major FP32 development queue. Supply persistent storage for checkpoints."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .r4b_data import Panel, SIDES, digest
from .r4b_models import Model, losses


def scale(x, fit):
    z = np.sign(x) * np.log1p(abs(x))
    train = z[fit].reshape(-1, x.shape[-1])
    return ((z - train.mean(0)) / train.std(0).clip(min=1e-4)).clip(-10, 10)


class Batch:
    def __init__(self, p, fit, kind, device="cpu", dtype=torch.float32):
        self.p, self.kind, self.device, self.dtype = p, kind, device, dtype
        self.common, self.local, self.change = [
            scale(x, fit) for x in (p.common, p.local, p.change)
        ]

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=self.dtype)

    @lru_cache(256)
    def arrays(self, key):
        keys = (
            ("pixel", "image")
            if self.kind == "V"
            else (
                "arc",
                "src",
                "dst",
                "edge",
                "path",
                "offsets",
                "origin",
                "dist",
                "region",
                "road",
                "length",
                "flow",
            )
        )
        with np.load(self.p.root / "features" / (key + ".npz")) as z:
            return {k: z[k] for k in (*keys, "pi", "od")}

    def inputs(self, ids):
        p = self.p
        keys = [p.pairs[i][s] for i in ids for s in SIDES]
        maps = [
            {
                k: self.tensor(x)
                if x.dtype.kind == "f" or k == "od"
                else torch.as_tensor(x, dtype=torch.long, device=self.device)
                for k, x in self.arrays(key).items()
            }
            for key in keys
        ]
        same = torch.tensor([a == b for a, b in zip(keys[::2], keys[1::2])], device=self.device)
        return (
            maps,
            self.tensor(self.common[ids]).flatten(0, 1),
            self.tensor(self.local[ids]).flatten(0, 1),
            self.tensor(self.change[ids]),
            self.tensor(p.common[ids, :, :3]).flatten(0, 1),
            self.tensor(p.local[ids, :, :, 0]).flatten(0, 1),
            same,
        )

    def targets(self, ids):
        return tuple(
            self.tensor(x[ids]) for x in (self.p.y, self.p.cell, self.p.weights, self.p.gross)
        )


def schedule(p, fit, seed, epoch):
    groups = np.unique(p.base[fit])
    selected = []
    for j, g in enumerate(groups):
        ids = fit[p.base[fit] == g]
        cycle, offset = divmod(epoch - 1, len(ids))
        selected.append(np.random.default_rng([seed, j, cycle, 1]).permutation(ids)[offset])
    return np.random.default_rng([seed, epoch, 2]).permutation(selected)


def rate(epoch):
    if epoch <= 5:
        return 0.0006 * epoch / 5
    return 0.00003 + 0.000285 * (1 + math.cos(math.pi * min(115, epoch - 5) / 115))


def decision(history, train):
    epoch = len(train)
    if epoch < 60:
        return None
    best = min(history, key=history.get)
    if epoch >= 120:
        late = best > 105 and history[best] <= 0.99 * min(v for k, v in history.items() if k <= 100)
        if epoch == 120 and not late:
            return "budget-limited" if best > 105 else "cap"
        if epoch >= 160:
            return "budget-limited" if best > 145 else "extended cap"
        return None
    previous = min(v for k, v in history.items() if k <= epoch - 30)
    if (
        not any(
            history[k] <= 0.995 * min(v for j, v in history.items() if j < k)
            for k in history
            if k > epoch - 30
        )
        and history[best] > 0.995 * previous
        and np.mean(train[-10:]) > 0.99 * np.mean(train[-20:-10])
    ):
        return "plateau"
    return None


def optimizer(model):
    params = list(model.parameters())
    return torch.optim.AdamW(
        [
            dict(params=[p for p in params if p.ndim > 1], weight_decay=0.01),
            dict(params=[p for p in params if p.ndim <= 1], weight_decay=0.0),
        ],
        lr=rate(1),
    )


def step(model, opt, batch, ids, diagnose=False):
    model.train()
    opt.zero_grad(set_to_none=True)
    total = 0.0
    norms = []
    for i in ids:
        out = model(*batch.inputs([i]))
        tasks = losses(out, batch.targets([i]))
        if diagnose and not norms:
            for task in tasks:
                grad = torch.autograd.grad(
                    task, tuple(model.parameters()), retain_graph=True, allow_unused=True
                )
                norms.append(sum(g.square().sum() for g in grad if g is not None).sqrt().item())
        loss = tasks.sum() / len(ids)
        loss.backward()
        total = total + loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return total.item(), norms


@torch.no_grad()
def predict(model, batch, ids):
    model.eval()
    outputs = [model(*batch.inputs([i])) for i in ids]
    y, c, g = (torch.cat(x).cpu().numpy() for x in zip(*outputs))
    return dict(ids=ids, y=y, cell=c, gross=g, delta=y[:, 1, 0] - y[:, 0, 0])


def stop_score(p, ids, y, delta, **extra):
    mask = p.primary[ids]
    e = abs(y - p.y[ids]).mean(1)
    d = abs(delta - p.delta[ids])
    return 25 * (
        p.average(ids[mask], e[mask, 0]) / 10
        + p.average(ids[mask], d[mask]) / 3
        + p.average(ids, e[:, 2]) / 5
        + p.average(ids, d) / 3
    )


def save(folder, model, opt, state):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "state.tmp"
    torch.save(
        dict(
            **state,
            model=model.state_dict(),
            opt=opt.state_dict(),
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        ),
        tmp,
    )
    path = folder / f"{len(state['train']):03d}-{digest(tmp)}.pt"
    tmp.replace(path)
    if digest(path) != path.stem.split("-")[1]:
        raise IOError("Checkpoint write failed")


def restore(folder, model, opt, signature):
    files = sorted(folder.glob("*.pt"), reverse=True)
    for file in files:
        if digest(file) != file.stem.split("-")[-1]:
            continue
        state = torch.load(file, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Changed data, code or fit configuration")
        model.load_state_dict(state.pop("model"))
        opt.load_state_dict(state.pop("opt"))
        torch.set_rng_state(state.pop("rng"))
        cuda = state.pop("cuda")
        if cuda:
            torch.cuda.set_rng_state_all(cuda)
        return state
    if files:
        raise IOError("No verified checkpoint")


def train(p, folder, kind, fold, seed, device):
    fit, stop, test = p.split(fold)
    torch.manual_seed(seed)
    batch = Batch(p, fit, kind, device)
    model = Model(kind, p.common.shape[-1], p.change.shape[-1]).to(device)
    opt = optimizer(model)
    signature = [
        kind,
        fold,
        seed,
        digest(p.root / "manifest.json"),
        *[
            digest(Path(__file__).with_name("r4b_" + n + ".py"))
            for n in ("models", "train", "data")
        ],
    ]
    state = restore(folder, model, opt, signature) or dict(
        signature=signature,
        train=[],
        history={},
        best=None,
        done=None,
        grad=[],
        seconds=[],
        env=[],
        peak=[],
    )
    gpu = device == "cuda"
    state["env"].append(
        [
            platform.python_version(),
            str(torch.__version__),
            np.__version__,
            torch.cuda.get_device_name() if gpu else "cpu",
            len(state["train"]),
        ]
    )
    while not state["done"]:
        start = time.monotonic()
        epoch = len(state["train"]) + 1
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        for group in opt.param_groups:
            group["lr"] = rate(epoch)
        order = schedule(p, fit, seed, epoch)
        total = 0.0
        for j in range(0, len(order), 8):
            ids = order[j : j + 8]
            loss, norms = step(model, opt, batch, ids, j == 0 and epoch % 5 == 0)
            total += loss * len(ids)
            if norms:
                state["grad"].append(norms)
        state["train"].append(total / len(order))
        if epoch % 5 == 0:
            score = float(stop_score(p, **predict(model, batch, stop)))
            if not math.isfinite(score):
                raise ValueError("Nonfinite stop metric")
            if score < min(state["history"].values(), default=math.inf):
                state["best"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            state["history"][epoch] = score
            state["done"] = decision(state["history"], state["train"])
        state["seconds"].append(time.monotonic() - start)
        state["peak"].append(torch.cuda.max_memory_allocated() if gpu else 0)
        if epoch % 5 == 0:
            save(folder, model, opt, state)
            print(kind, fold, seed, epoch, score, state["done"], flush=True)
    model.load_state_dict(state.pop("best"))
    tmp = folder / "predictions.tmp.npz"
    np.savez(tmp, **predict(model, batch, test))
    tmp.replace(folder / "predictions.npz")
    state["selected"] = min(state["history"], key=state["history"].get)
    (folder / "history.json").write_text(json.dumps(state))
    batch.arrays.cache_clear()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("root", type=Path)
    args.add_argument("output", type=Path)
    args.add_argument("--seed", type=int, choices=(71, 72, 73), default=71)
    args.add_argument("--models", nargs="+", choices=("V", "G"), default=["V", "G"])
    config = args.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU queue requires CUDA")
    p = Panel(config.root)
    for fold in range(1, 4):
        for kind in config.models:
            train(p, config.output / f"{kind}{fold}-{config.seed}", kind, fold, config.seed, "cuda")


if __name__ == "__main__":
    main()
