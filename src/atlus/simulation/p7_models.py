"""Shared graph network, paired local and downstream operators."""

import numpy as np
import torch
from torch import nn
from .r4p6_models import Model as Base, pack as base_pack, signed


def pack(maps, kind, device):
    m = base_pack(maps, "G", device)
    if kind == "G":
        return m
    parts = {}
    a = e = s = 0
    for b, x in enumerate(maps):
        if "live" in x:
            for key, offset in [("live", a), ("move", e), ("upstream", s), ("downstream", s)]:
                parts.setdefault(key, []).append(x[key] + offset)
            for key in ("window", "gate", "route", "ready"):
                parts.setdefault(key, []).append(x[key])
            parts.setdefault("batch", []).append(np.full(len(x["live"]), b))
            s += len(x["live"])
        a += len(x["arc"])
        e += len(x["edge"])
    for k, values in parts.items():
        m[k] = torch.as_tensor(
            np.concatenate(values),
            device=device,
            dtype=torch.float32 if k in ("window", "gate", "route", "ready") else torch.long,
        )
    return m


def propagate(p, i, j, weight, kind):
    r = p
    result = []
    for step in range(1, 7):
        transfer = r.new_zeros(r.shape).index_add_(0, i, weight * r[j if kind == "Q" else i])
        r = p + (1 - p) * 0.9 * transfer
        if step in (1, 3, 6):
            result.append(r)
    return result


class Pressure(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.local = nn.Sequential(nn.Linear(37, 32), nn.GELU(), nn.Linear(32, 17))
        self.movement = nn.Sequential(nn.Linear(42, 32), nn.GELU(), nn.Linear(32, 1))
        self.gru = nn.GRU(40, 32, batch_first=True)
        self.trajectory = nn.Linear(32, 4)
        self.project = nn.Linear(32, 64, bias=False)
        nn.init.xavier_uniform_(self.project.weight, gain=0.1)
        self.strength = 1.0

    def forward(self, m, n):
        road = m["arc"][m["live"]]
        edge = m["edge"][m["move"]]
        x = m["window"]
        arc = torch.cat(
            [
                signed(road[:, :1]),
                road[:, 1:2],
                signed(road[:, 2:5]),
                road[:, 5:11],
                signed(road[:, 11:]),
            ],
            1,
        )
        fields = torch.cat(
            [signed(x[:, :, :5]), x[:, :, 5:8], signed(x[:, :, 8:12]), x[:, :, 12:]], 2
        )
        values = self.local(torch.cat([arc[:, None, :].expand(-1, 7, -1), fields], 2))
        z = values[:, :, :16]
        p = values[:, :, 16].sigmoid() * m["ready"]
        i, j = m["upstream"], m["downstream"]
        gate = m["gate"]
        turns = torch.cat([edge[:, :7], signed(edge[:, 7:])], 1)
        logits = self.movement(
            torch.cat([z[i], z[j], turns[:, None, :].expand(-1, 7, -1), signed(gate[:, :, 1:])], 2)
        ).squeeze(-1)
        states = propagate(p, i, j, self.strength * gate[:, :, 0] * logits.sigmoid(), self.kind)
        h = torch.cat([z, torch.stack([p, *states], 2)], 2).flatten(1)
        b = m["batch"]
        w = m["route"][:, None]
        scale = h.new_zeros((n, 1)).index_add_(0, b, w)
        mean = h.new_zeros((n, 140)).index_add_(0, b, h * w) / scale.clamp(min=1e-8)
        peak = h.new_full((n, 140), -torch.inf).scatter_reduce_(
            0, b[:, None].expand_as(h), h, "amax"
        )
        valid = scale > 0
        seq = torch.cat([mean.view(n, 7, 20), torch.where(valid, peak, 0.0).view(n, 7, 20)], 2)
        out, _ = self.gru(seq)
        probs = self.trajectory(out).softmax(-1)
        fractions = torch.stack(
            [probs[:, :, 0] + probs[:, :, 1], probs[:, :, 1], probs[:, :, 2]], 2
        )
        return self.project(out[:, -1]) * valid, fractions * valid[:, :, None]


class Model(Base):
    def __init__(self, kind, tier, fit):
        super().__init__("G", tier, fit)
        if kind not in "GLQ":
            raise ValueError(kind)
        self.kind = kind
        if kind != "G":
            self.pressure = Pressure(kind)

    def forward(self, x, m=None, bypass=False, return_map=False):
        times = x.new_zeros((len(x), 7, 3))
        spatial = None
        if not bypass and self.kind != "G" and "live" in m:
            ctx = ((signed(x[:, -9:]) - self.mean) / self.sd).clamp(-10, 10)
            pressure, times = self.pressure(m, len(x))
            spatial = self.encoder(m, ctx) + pressure
        pred, spatial = super().forward(x, m, spatial=spatial, bypass=bypass, return_map=True)
        return (pred, spatial, times) if return_map else pred
