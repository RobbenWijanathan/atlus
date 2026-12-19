"""Local R3 grouped training primitives. No queue, credentials or automatic launch."""

import math
from pathlib import Path
import random

import numpy as np
import torch

from .ann_v2_bundle import average, open_bundle
from .ann_v2_fast import loss_sum
from .ann_v2_models import statistics
from .ann_v2_r3_inputs import batch, policies
from .ann_v2_r3_models import Vision, Graph
from .ann_v2_train import checkpoint, partition

MODELS = {"vision": Vision, "graph": Graph}


def training_fold(root, fold, encoder):
    """No excluded-group targets in training data or normalization."""
    root = Path(root)
    rows = open_bundle(root)
    groups, test = partition(rows, fold)
    data = {}
    for members in groups.values():
        for idx in members:
            folder = root / rows[idx]["city"]
            items = list(policies(folder, encoder))
            with np.load(folder / "y.npz") as f:
                target = average(f["labels"]).astype(np.float32)
            data[idx] = (items, target)
    stats = statistics(item for items, _ in data.values() for item in items)
    return data, groups, test, stats


def initialize(encoder, stats, seed, device):
    random.seed(seed)
    torch.manual_seed(seed)
    model = MODELS[encoder](stats).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    return model, opt, np.random.default_rng(seed)


def epoch(model, opt, data, groups, rng, microbatch=2, cache=None):
    """One update per eight metros. Microbatching must not reweight policies."""
    if microbatch not in (1, 2, 4, 8):
        raise ValueError("Invalid policy block size")
    device = model.demand.device
    names = sorted(groups)
    order = rng.permutation(len(names))
    model.train()
    for start in range(0, len(names), 8):
        chunk = order[start : start + 8]
        opt.zero_grad(set_to_none=True)
        for j in chunk:
            indices = groups[names[j]]
            for idx in indices:
                items, y = data[idx]
                if len(items) != 8 or y.shape != (8, 4, 2):
                    raise ValueError("Incomplete map")
                targets = torch.as_tensor(y, device=device)
                for offset in range(0, 8, microbatch):
                    block = slice(offset, offset + microbatch)
                    key = (idx, offset, microbatch)
                    inputs = cache.get(key) if cache is not None else None
                    if inputs is None:
                        inputs = batch(items[block], model.encoder, device)
                        if cache is not None and torch.cuda.memory_allocated(device) < 2 * 1024**3:
                            cache[key] = inputs
                    pred = model(inputs)
                    loss = loss_sum((pred, None), targets[block], None)
                    (loss / (8 * len(indices) * len(chunk))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()


def save_state(path, identity, completed, model, opt, rng, seconds):
    """Save at epoch boundaries. The caller binds code, fold and data hashes in identity."""
    if model.encoder != identity.get("encoder", identity.get("kind", "").removeprefix("r3_")):
        raise ValueError("Wrong architecture")
    checkpoint(
        Path(path),
        dict(
            identity=identity,
            epoch=completed,
            seconds=seconds,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            numpy=rng.bit_generator.state,
            python=random.getstate(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(model.demand.device) if model.demand.is_cuda else None,
        ),
    )


def resume(path, identity, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity:
        raise ValueError("Checkpoint identity mismatch")
    stats = {k[6:]: v for k, v in state["model"].items() if k.startswith("scale_")}
    encoder = identity.get("encoder", identity.get("kind", "").removeprefix("r3_"))
    model, opt, rng = initialize(encoder, stats, 0, device)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["numpy"]
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if model.demand.is_cuda and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], model.demand.device)
    return model, opt, rng, state["epoch"], state["seconds"]


def lower_bound(complete_group_losses):
    """Only supply one squared loss per verified group after averaging all three seeds."""
    losses = np.asarray(complete_group_losses, dtype=float)
    if losses.ndim != 1 or len(losses) > 96 or not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Invalid completed-group losses")
    return math.sqrt(losses.sum() / 96)
