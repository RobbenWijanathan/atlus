"""Conditional map predictors. A forward pass returns the four demand levels."""

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence

BASELINES = ("mean", "directness", "ridge", "trees")
NETS = (
    "dense",
    "sets",
    "junction",
    "road",
    "route",
    "aux",
    "aggregate",
    "road_geometry",
    "sets_geometry",
    "shuffled",
)
# NETS is the historical benchmark cohort. Preserve it for replay of the T4 study.
PRIMARY_NETS = ("dense", "cnn", "road", "route")
PRIMARY = BASELINES + PRIMARY_NETS
REGISTRY = NETS + ("cnn",)
WIDTH = 64


def summarize(x, geometry=False):
    road, turn, route = x["road"], x["turn"], x["route"]
    context = x["context"][0, 2:]
    if geometry:
        road, turn, route, context = road.copy(), turn.copy(), np.zeros_like(route), context.copy()
        road[:, -1] = 0
        turn[:, -1] = 0
        context[4:] = 0

    def moments(a):
        if not len(a):
            return np.zeros(3 * a.shape[1])
        return np.concatenate([a.mean(0), a.std(0), a.max(0)])

    return np.concatenate(
        [
            [len(road), len(turn), road[:, 0].sum(), len(x["conflicts"])],
            context,
            moments(road),
            moments(turn),
            moments(route),
        ]
    ).astype("f")


DIMS = dict(road=18, turn=14, route=9, summary=134)


def statistics(stream):
    """Stable pooled population moments over training maps only."""
    sums = {k: np.zeros((2, d)) for k, d in DIMS.items()}
    sizes = {k: 0 for k in sums}
    for x in stream:
        if "pixels" in x:
            from .ann_v2_raster import CHANNELS, PIXELS

            bins = x["pixels"] // PIXELS
            values = x["values"].astype(float)
            sums.setdefault("raster", np.zeros((2, CHANNELS)))
            sizes["raster"] = sizes.get("raster", 0) + PIXELS
            sums["raster"][0] += np.bincount(bins, weights=values, minlength=CHANNELS)
            sums["raster"][1] += np.bincount(bins, weights=values**2, minlength=CHANNELS)
        for k in DIMS:
            a = np.atleast_2d(x[k]).astype("d")
            sums[k][0] += a.sum(0)
            sums[k][1] += (a * a).sum(0)
            sizes[k] += len(a)
    if not sizes["summary"]:
        raise ValueError("No training records")
    if "raster" in sizes and sizes["raster"] != sizes["summary"] * PIXELS:
        raise ValueError("Mixed image and non-image inputs")
    for k in sums:
        mean, sq = sums[k] / max(sizes[k], 1)
        sd = np.sqrt(np.maximum(sq - mean**2, 0))
        sums[k] = np.stack([mean, np.where(sd > 1e-5, sd, 1)]).astype("f")
    return sums


def prepare(x, geometry=False, *, raster=None):
    result = dict(x, summary=summarize(x, geometry))
    if raster is not None:
        if geometry:
            raise ValueError("Cannot remove probe information from a rendered image")
        result["pixels"], result["values"] = raster
    if geometry:
        for k in ("road", "turn"):
            result[k] = x[k].copy()
            result[k][:, -1] = 0
        result["route"] = np.empty((0, 9), np.float32)
    return result


def path_order(ptr, shuffle=False):
    """Pack full paths by time step. Never truncate a path or pad disconnected trips."""
    lengths = np.diff(ptr)
    ids = np.flatnonzero(lengths)
    if not len(ids):
        return None
    ids = ids[np.argsort(-lengths[ids], kind="stable")]
    n = lengths[ids]
    sizes = np.cumsum(np.bincount(n)[::-1])[::-1][1:].copy()
    times = np.repeat(np.arange(len(sizes)), sizes)
    position = np.arange(n.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    owner = ids[position]
    visits = ptr[owner] + times
    if shuffle:
        rng = np.random.default_rng(41)
        order = np.arange(ptr[-1])
        for i in ids:
            rng.shuffle(order[ptr[i] : ptr[i + 1]])
        visits = order[visits]
    return visits, owner, sizes


def tensors(x, device, kind):
    if kind == "cnn":
        from .ann_v2_raster import batch_images

        return {
            k: torch.as_tensor(v, device=device)
            for k, v in dict(batch_images([x]), summary=x["summary"]).items()
        }
    needs = {"summary"}
    if kind not in ("dense", "aggregate"):
        needs.update(("road", "turn"))
    if kind == "junction":
        needs.add("ends")
    if kind in ("road", "road_geometry", "route", "aux", "shuffled"):
        needs.update(("movement", "conflicts"))

    def to(a):
        return torch.as_tensor(a, device=device)

    out = {k: to(x[k]) for k in needs}
    out["nodes"] = len(x.get("xy", ()))
    if kind in ("route", "aux", "shuffled"):
        out["route"] = to(x["route"])
        packed = path_order(x["path_ptr"], kind == "shuffled")
        if packed:
            visits, owner, sizes = packed
            out["visits"] = to(x["paths"][visits])
            out["owner"] = to(owner)
            out["sizes"] = torch.from_numpy(sizes).long()  # packed GRU requires CPU lengths
    return out


def mlp(d, h=WIDTH):
    return nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())


def mix(values, index, n):
    sums = values.new_zeros(n, values.shape[-1]).index_add_(0, index, values)
    count = values.new_zeros(n, 1).index_add_(0, index, values.new_ones(len(values), 1))
    return sums, sums / count.clamp_min(1)


def pool(h, w):
    return (h * w[:, None]).sum(0) / w.sum().clamp_min(1e-8)


class Predictor(nn.Module):
    def __init__(self, kind, stats):
        super().__init__()
        if kind not in REGISTRY:
            raise ValueError(kind)
        self.kind = kind
        names = list(DIMS) + (["raster"] if kind == "cnn" else [])
        for k in names:
            self.register_buffer("scale_" + k, torch.as_tensor(stats[k]))
        q = torch.arange(1, 5, dtype=torch.float32)
        self.register_buffer("demand", torch.stack([q / 4, (1000 * q).log()], 1))
        self.summary = mlp(DIMS["summary"])
        d = WIDTH
        if kind == "cnn":
            from .ann_v2_raster import image_encoder

            self.image = image_encoder()
            d += WIDTH
        elif kind not in ("dense", "aggregate"):
            self.road = mlp(18)
            self.turn = mlp(14)
            d += 4 * WIDTH
        if kind == "junction":
            self.node = mlp(2 * WIDTH)
            self.update = nn.GRUCell(2 * WIDTH, WIDTH)
        if kind in ("road", "road_geometry", "route", "aux", "shuffled"):
            self.message = mlp(3 * WIDTH)
            self.compete = mlp(3 * WIDTH)
            self.update = nn.GRUCell(5 * WIDTH, WIDTH)
        if kind in ("route", "aux", "shuffled"):
            self.trip = mlp(9)
            self.sequence = nn.GRU(2 * WIDTH, 32, bidirectional=True)
            self.path = mlp(WIDTH + 1)
        if kind == "aux":
            self.halt = nn.Sequential(mlp(WIDTH + 2, 32), nn.Linear(32, 1), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Linear(d + 2, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
            nn.Sigmoid(),
        )

    def norm(self, k, x):
        mean, sd = getattr(self, "scale_" + k)
        return (x[k] - mean) / sd

    def encode_routes(self, x, h):
        if "visits" not in x:
            return torch.zeros_like(h)
        r = self.trip(self.norm("route", x))
        ids, owner = x["visits"], x["owner"]
        packed = PackedSequence(torch.cat([h[ids], r[owner]], 1), x["sizes"])
        states = self.sequence(packed)[0].data
        weights = x["route"][owner, -1:]
        total = h.new_zeros(len(h), 1).index_add_(0, ids, weights)
        avg = h.new_zeros(h.shape).index_add_(0, ids, states * weights) / total.clamp_min(1e-8)
        return self.path(torch.cat([avg, total.log1p()], 1)) * (total > 0)

    def propagate(self, x, h, t):
        if self.kind == "junction":
            a, b = x["ends"].T
            nodes = self.node(torch.cat([mix(h, i, x["nodes"])[1] for i in (a, b)], 1))
            for _ in range(3):
                incoming = mix(nodes[a], b, len(nodes))[1]
                outgoing = mix(nodes[b], a, len(nodes))[1]
                nodes = self.update(torch.cat([incoming, outgoing], 1), nodes)
            return self.update(torch.cat([nodes[a], nodes[b]], 1), h)
        if not hasattr(self, "message"):
            return h
        a, b = x["movement"].T
        i, j, yields = x["conflicts"].T
        paths = self.encode_routes(x, h) if hasattr(self, "sequence") else h.new_zeros(h.shape)
        for _ in range(3):
            raw = self.message(torch.cat([h[a], h[b], t], 1))
            opposing = raw[j]
            conflicts = mix(opposing, i, len(t))[1]
            priority = mix(opposing * yields[:, None], i, len(t))[0]
            message = self.compete(torch.cat([raw, conflicts, priority], 1))
            context = torch.cat([*mix(message, b, len(h)), *mix(message, a, len(h)), paths], 1)
            h = self.update(context, h)
        return h

    def encode_image(self, x, n):
        from .ann_v2_raster import CHANNELS, SIDE

        image = x["values"].new_zeros((n, CHANNELS, SIDE, SIDE))
        image.view(-1).index_copy_(0, x["pixels"], x["values"])
        mean, sd = self.scale_raster
        return self.image(image.sub_(mean[:, None, None]).div_(sd[:, None, None]))

    def forward(self, x):
        parts = [self.summary(self.norm("summary", x))]
        if self.kind == "cnn":
            parts.append(self.encode_image(x, 1)[0])
        auxiliary = None
        if hasattr(self, "road"):
            h, t = self.road(self.norm("road", x)), self.turn(self.norm("turn", x))
            h = self.propagate(x, h, t)
            parts.extend(
                [
                    pool(h, x["road"][:, 0]),
                    h.amax(0),
                    pool(h, x["road"][:, -1]),
                    t.sum(0) / max(len(t), 1),
                ]
            )
            if self.kind == "aux":
                auxiliary = self.halt(
                    torch.cat(
                        [h.expand(4, -1, -1), self.demand[:, None, :].expand(-1, len(h), -1)], 2
                    )
                ).squeeze(-1)
        state = torch.cat(parts).expand(4, -1)
        return self.head(torch.cat([state, self.demand], 1)), auxiliary


def objective(pred, y, halt=None):
    outputs, aux = pred
    loss = ((outputs[:, 0] - y[:, 0]) ** 2 + 0.1 * (outputs[:, 1] - y[:, 1]) ** 2).mean()
    if aux is not None:
        # [load, bank, engine, road]. Missing road telemetry has zero weight.
        mask = torch.isfinite(halt)
        errors = ((aux[:, None, None, :] - halt.nan_to_num()) ** 2 * mask).sum(-1)
        count = mask.sum(-1)
        means = errors / count.clamp_min(1)
        banks = means.sum(-1) / (count > 0).sum(-1).clamp_min(1)
        loss = loss + 0.1 * (banks.sum(-1) / (count.sum(-1) > 0).sum(-1).clamp_min(1)).mean()
    return loss
