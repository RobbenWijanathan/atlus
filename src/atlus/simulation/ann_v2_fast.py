"""Exact full-path policy batching and bounded static caches for V2."""

from collections import OrderedDict
import numpy as np
import torch
from .ann_v2_models import path_order, objective

PATH_MODELS = ("route", "aux", "shuffled")
ROAD_MODELS = ("road", "road_geometry", *PATH_MODELS)


def share_inputs(maps):
    """Intern identical columns within a drawing only. Do not cache model states."""
    for key in (
        "xy",
        "ends",
        "road",
        "movement",
        "conflicts",
        "paths",
        "path_ptr",
        "route",
        "turn",
    ):
        choices = []
        for item in maps:
            if key not in item:
                continue
            a = item[key]
            reused = next(
                (
                    b
                    for b in choices
                    if a is b
                    or (a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b))
                ),
                None,
            )
            if reused is not None:
                item[key] = reused
            else:
                choices.append(a)


def packed_visits(items, kind, offsets):
    # Restart the shuffle RNG per policy, exactly as the serial baseline does.
    # For a shared mask both order and visit membership can be reused.
    order_by_ptr = {}
    packed = []
    for item in items:
        ptr = item["path_ptr"]
        key = id(ptr)
        if key not in order_by_ptr:
            order_by_ptr[key] = path_order(ptr, kind == "shuffled")
        packed.append(order_by_ptr[key])
    if not any(p is not None for p in packed):
        return {}
    if all(p is packed[0] for p in packed):
        visit, owner, sizes = packed[0]
        # Interleave the same length-sorted sequence at each time step.
        # This preserves the path identity across consecutive GRU steps.
        ids = np.stack([x["paths"][visit] + off[1] for x, off in zip(items, offsets)], axis=1)
        owners = owner[:, None] + offsets[:, 3]
        return dict(visits=ids.ravel(), owner=owners.ravel(), sizes=sizes * len(items))
    # Different lengths need a global ordering. Recover each policy's original
    # (or shuffled) flat order before sorting the disjoint union by length.
    parts, counts = [], []
    for x, off, p in zip(items, offsets, packed):
        counts.append(np.diff(x["path_ptr"]))
        if p is None:
            continue
        seq = x["paths"]
        if kind == "shuffled":
            pos = path_order(x["path_ptr"])[0]
            seq = np.empty_like(seq)
            seq[pos] = x["paths"][p[0]]
        parts.append(seq + off[1])
    visits, owner, sizes = path_order(np.r_[0, np.concatenate(counts)].cumsum())
    return dict(visits=np.concatenate(parts)[visits], owner=owner, sizes=sizes)


def combine(items, kind, packed=None):
    """Build block-diagonal incidence with no paths or conflicts across samples."""
    graph = dict(summary=np.stack([x["summary"] for x in items]))
    if kind == "cnn":
        from .ann_v2_raster import batch_images

        return dict(graph, **batch_images(items))
    if kind in ("dense", "aggregate"):
        return graph
    sizes = np.array(
        [[len(x["xy"]), len(x["road"]), len(x["turn"]), len(x["route"])] for x in items],
        dtype=np.int64,
    )
    offsets = sizes.cumsum(0) - sizes
    graph.update(
        nodes=int(sizes[:, 0].sum()),
        roads=tuple(sizes[:, 1].tolist()),
        turns=tuple(sizes[:, 2].tolist()),
    )
    for key in ("road", "turn"):
        graph[key] = np.concatenate([x[key] for x in items])
    if kind == "junction":
        graph["ends"] = np.concatenate([x["ends"] + off[0] for x, off in zip(items, offsets)])
    if kind in ROAD_MODELS:
        graph["movement"] = np.concatenate(
            [x["movement"] + off[1] for x, off in zip(items, offsets)]
        )
        graph["conflicts"] = np.concatenate(
            [x["conflicts"] + [off[2], off[2], 0] for x, off in zip(items, offsets)]
        )
    if kind in PATH_MODELS:
        graph["route"] = np.concatenate([x["route"] for x in items])
        graph.update(packed if packed is not None else packed_visits(items, kind, offsets))
    return graph


def move(batch, device):
    return {
        k: torch.as_tensor(v, device="cpu" if k == "sizes" else device)
        if isinstance(v, np.ndarray)
        else v
        for k, v in batch.items()
    }


def forward(model, x):
    """Share all Predictor parameters and propagation logic with the serial path."""
    parts = [model.summary(model.norm("summary", x))]
    n = len(parts[0])
    if model.kind == "cnn":
        parts.append(model.encode_image(x, n))
    aux = None
    if hasattr(model, "road"):
        h, t = model.road(model.norm("road", x)), model.turn(model.norm("turn", x))
        h = model.propagate(x, h, t)
        if len(set(x["roads"])) == 1:
            z = h.reshape(n, x["roads"][0], -1)

            def weighted(col):
                w = x["road"][:, col].reshape(n, -1, 1)
                return (z * w).sum(1) / w.sum(1).clamp_min(1e-8)

            parts.extend([weighted(0), z.amax(1), weighted(-1)])
        else:
            from .ann_v2_models import pool

            chunks = list(zip(h.split(x["roads"]), x["road"].split(x["roads"])))
            parts.extend(
                [
                    torch.stack([pool(z, r[:, 0]) for z, r in chunks]),
                    torch.stack([z.amax(0) for z, r in chunks]),
                    torch.stack([pool(z, r[:, -1]) for z, r in chunks]),
                ]
            )
        parts.append(torch.stack([v.sum(0) / max(1, len(v)) for v in t.split(x["turns"])]))
        if model.kind == "aux":
            aux = model.halt(
                torch.cat([h.expand(4, -1, -1), model.demand[:, None, :].expand(-1, len(h), -1)], 2)
            ).squeeze(-1)
            aux = aux.split(x["roads"], dim=1)
    state = torch.cat(parts, 1)[:, None, :].expand(-1, 4, -1)
    y = model.head(torch.cat([state, model.demand.expand(n, -1, -1)], 2))
    return y, aux


def loss_sum(pred, labels, halt):
    y, aux = pred
    loss = (
        ((y[:, :, 0] - labels[:, :, 0]).square() + 0.1 * (y[:, :, 1] - labels[:, :, 1]).square())
        .mean(1)
        .sum()
    )
    if aux is not None:
        # Equal road counts within one drawing. Keep each policy's separate mask.
        if isinstance(halt, tuple):
            return torch.stack(
                [objective((p, a), v, h) for p, a, v, h in zip(y, aux, labels, halt)]
            ).sum()
        mask = torch.isfinite(halt)
        errors = ((torch.stack(aux)[:, :, None, None, :] - halt.nan_to_num()).square() * mask).sum(
            -1
        )
        count = mask.sum(-1)
        means = errors / count.clamp_min(1)
        banks = means.sum(-1) / (count > 0).sum(-1).clamp_min(1)
        loss = loss + 0.1 * (banks.sum(-1) / (count.sum(-1) > 0).sum(-1).clamp_min(1)).mean(1).sum()
    return loss


class BatchCache:
    """One map per entry, with multiple disjoint policy graphs in each pass."""

    def __init__(self, ds, kind, device, limit_mib=2048, max_visits=400000):
        self.ds, self.kind, self.device = ds, kind, device
        self.limit, self.max_visits = limit_mib * 2**20, max_visits
        self.used = 0
        self.cached = OrderedDict()
        self.builds = 0
        self.packing = {}

    def blocks(self, items):
        # Group policies by identical turn mask. Bound activation memory by visits.
        if self.kind == "cnn":
            return [tuple(range(i, min(i + 2, len(items)))) for i in range(0, len(items), 2)]
        if self.kind not in PATH_MODELS:
            return [tuple(range(len(items)))]
        masks = {}
        for j, x in enumerate(items):
            masks.setdefault((id(x["paths"]), id(x["path_ptr"])), []).append(j)
        blocks = []
        for indices in masks.values():
            n = len(items[indices[0]]["paths"])
            size = max(1, self.max_visits // max(1, n))
            blocks.extend(tuple(indices[j : j + size]) for j in range(0, len(indices), size))
        return blocks

    def get(self, i):
        if i in self.cached:
            self.cached.move_to_end(i)
            return self.cached[i][0]
        self.builds += 1
        examples = list(self.ds.examples(i, self.kind))
        items = [e[0] for e in examples]
        if self.kind in PATH_MODELS:
            share_inputs(items)
        batches, size = [], 0
        for ids in self.blocks(items):
            raw = combine([items[j] for j in ids], self.kind, self.packing.get((i, ids)))
            if self.kind in PATH_MODELS and (i, ids) not in self.packing:
                # The host-side visit order survives GPU eviction.
                self.packing[i, ids] = {k: raw[k] for k in ("visits", "owner", "sizes") if k in raw}
            labels = np.stack([examples[j][1] for j in ids])
            raw["labels"] = labels
            if self.kind == "aux":
                raw["halt"] = np.stack([examples[j][2] for j in ids])
            # Only retain entries within the byte budget. Evicted maps can be rebuilt.
            size += sum(x.nbytes for x in raw.values() if isinstance(x, np.ndarray))
            gpu = move(raw, self.device)
            y, h = gpu.pop("labels"), gpu.pop("halt", None)
            batches.append((ids, gpu, y, h))
        while self.cached and self.used + size > self.limit:
            self.used -= self.cached.popitem(last=False)[1][1]
        if size <= self.limit:
            self.cached[i] = batches, size
            self.used += size
        return batches


def epoch(model, opt, ds, groups, device, kind, order, cache=None):
    """Keep the original optimizer boundaries and nested group/map/policy weights."""
    from .ann_v2_models import tensors

    group_ids = sorted(groups)
    model.train()
    for pos in range(0, len(order), 8):
        chunk = order[pos : pos + 8]
        opt.zero_grad(set_to_none=True)
        for idx in chunk:
            members = groups[group_ids[idx]]
            scale = len(chunk) * len(members) * (1 if kind == "aggregate" else 8)
            for i in members:
                if cache is None:
                    for x, target, halt in ds.examples(i, kind):
                        graph = tensors(x, device, kind)
                        label = torch.as_tensor(target, device=device)
                        aux = torch.as_tensor(halt, device=device) if halt is not None else None
                        (objective(model(graph), label, aux) / scale).backward()
                else:
                    for _, graph, label, aux in cache.get(i):
                        (loss_sum(forward(model, graph), label, aux) / scale).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
