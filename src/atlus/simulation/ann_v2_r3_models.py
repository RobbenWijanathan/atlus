"""R3 local–global encoders using frozen R1 input and output conventions."""

import torch
from torch import nn

from .ann_v2_fast import forward as pooled_forward
from .ann_v2_models import Predictor, WIDTH, mix
from .ann_v2_r3_inputs import batch


class RegionContext(nn.Module):
    """Each owner is one drawing-policy pair. Empty graph regions are masked."""

    def __init__(self, side):
        super().__init__()
        self.enabled = True
        self.position = nn.Linear(2, WIDTH)
        self.norm1 = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 128), nn.GELU(), nn.Linear(128, WIDTH))
        self.gate = nn.Linear(2 * WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)
        nn.init.constant_(self.gate.bias, -2.0)
        ids = torch.arange(side * side)
        coords = torch.stack((ids % side, ids // side), 1)
        self.register_buffer("centers", (coords - (side - 1) / 2) / 4, persistent=False)

    def forward(self, h, region, owner, size):
        if not self.enabled:
            return h
        count = len(self.centers)
        idx = owner * count + region
        totals = h.new_zeros(size * count, WIDTH).index_add_(0, idx, h)
        freq = h.new_zeros(size * count).index_add_(0, idx, h.new_ones(len(h)))
        means = totals / freq[:, None].clamp_min(1)
        z = means.view(size, count, WIDTH) + self.position(self.centers)
        q = self.norm1(z)
        updates, _ = self.attention(
            q, q, q, key_padding_mask=freq.view(size, count) == 0, need_weights=False
        )
        z = z + updates
        v = (z + self.ffn(self.norm2(z))).reshape(-1, WIDTH)[idx]
        gate = self.gate(torch.cat((h, v), 1)).sigmoid()
        return h + gate * self.value(v)


class ImageContext(RegionContext):
    def __init__(self):
        super().__init__(8)
        i = torch.arange(32 * 32)
        # Image rows increase southward. Token coordinates increase northward.
        self.register_buffer("regions", (7 - i // 128) * 8 + (i % 32) // 4, persistent=False)

    def forward(self, features):
        n, c, h, w = features.shape
        if (h, w) != (32, 32):
            raise ValueError("Unexpected vision feature size")
        owner = torch.arange(n, device=features.device).repeat_interleave(h * w)
        cells = features.permute(0, 2, 3, 1).reshape(-1, c)
        out = super().forward(cells, self.regions.repeat(n), owner, n)
        return out.reshape(n, h, w, c).permute(0, 3, 1, 2)


class Vision(Predictor):
    encoder = "vision"

    def __init__(self, stats):
        super().__init__("cnn", stats)
        # Wrap only the parameter-free pyramid. Retain every R1 state key.
        self.image[-3] = nn.Sequential(ImageContext(), self.image[-3])

    @property
    def context(self):
        return self.image[-3][0]

    def forward(self, x):
        return pooled_forward(self, x)[0]


def demand_messages(h, pairs):
    """D counts have a common 1/4096 factor which cancels in weighted means."""
    start, end = pairs.T

    def aggregate(src, dst):
        total = torch.zeros_like(h).index_add_(0, src, h[dst])
        count = h.new_zeros(len(h), 1).index_add_(0, src, h.new_ones(len(src), 1))
        return total / count.clamp_min(1), count.log1p()

    out, a = aggregate(start, end)
    incoming, b = aggregate(end, start)
    return torch.cat((out, incoming, a, b), 1)


class Graph(Predictor):
    encoder = "graph"

    def __init__(self, stats):
        super().__init__("road", stats)
        self.od = nn.Linear(2 * WIDTH + 2, WIDTH)
        self.context = RegionContext(10)
        self.use_od = True

    def propagate(self, x, h, t):
        # Same shared R1 physical update in all rounds. Communication links
        # never modify movement indices, routing, conflict masks or legal turns.
        a, b = x["movement"].T
        i, j, yields = x["conflicts"].T
        empty = torch.zeros_like(h)
        for step in range(3):
            raw = self.message(torch.cat([h[a], h[b], t], 1))
            opposing = raw[j]
            conflicts = mix(opposing, i, len(t))[1]
            priority = mix(opposing * yields[:, None], i, len(t))[0]
            message = self.compete(torch.cat([raw, conflicts, priority], 1))
            local = torch.cat([*mix(message, b, len(h)), *mix(message, a, len(h)), empty], 1)
            h = self.update(local, h)
            if step == 0 and self.use_od:
                signals = demand_messages(h, x["od"])
                active = signals[:, -2:].sum(1, keepdim=True) > 0
                h = h + active * nn.functional.silu(self.od(signals))
            if step == 1:
                h = self.context(h, x["region"], x["owner"], len(x["roads"]))
        return h

    def forward(self, x):
        return pooled_forward(self, x)[0]


@torch.inference_mode()
def predict_map(model, items, microbatch=1):
    """Return [policy, load, endpoint] normalized estimates, in input order."""
    if len(items) != 8 or microbatch < 1:
        raise ValueError("Expected eight policies and a positive batch size")
    model.eval()
    return torch.cat(
        [
            model(batch(items[i : i + microbatch], model.encoder, model.demand.device))
            for i in range(0, 8, microbatch)
        ]
    )
