"""Independent drawing-only and assisted networks; no path, route or OD encoder."""

import numpy as np
import torch
from torch import nn
from .r4b_models import Vision, Regional, Round, scatter, weighted, signed


class Encoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "C":
            self.cnn = Vision()
            self.cnn.stages[0][0] = nn.Conv2d(20, 32, 4, stride=4)
        else:
            self.arc = nn.Linear(22, 64)
            self.rounds = nn.ModuleList(Round() for _ in range(3))
            for layer in self.rounds:
                for side in (layer.pred, layer.succ):
                    side.edge = nn.Linear(6, 132)
            self.pool = nn.Linear(129, 64)
            self.finish = nn.Linear(128, 64)
        self.scale = nn.Linear(9, 128)
        self.regions = nn.ModuleList([Regional(), Regional()])
        for layer in self.regions:
            del layer.od
        self.head = nn.Linear(128, 64)

    def forward(self, m, ctx):
        n = len(ctx)
        if self.kind == "C":
            z = ctx.new_zeros(n * 65536, 20)
            z[m["pixel"]] = signed(m["image"])
            z = z.view(n, 256, 256, 20).permute(0, 3, 1, 2)
            levels = []
            for stage, proj in zip(self.cnn.stages, self.cnn.proj):
                z = stage(z)
                h = proj(z)
                levels.extend(
                    [
                        nn.functional.adaptive_avg_pool2d(h, 8),
                        nn.functional.adaptive_max_pool2d(h, 8),
                    ]
                )
            t = self.cnn.pool(torch.cat(levels, 1).flatten(2).transpose(1, 2))
        else:
            x = self.arc(signed(m["arc"]))
            for layer in self.rounds[:2]:
                x = layer(x, m)
            a, r, w = m["road"], m["region"], m["length"]
            peak = x.new_full((64 * n, 64), -torch.inf).scatter_reduce_(
                0, r[:, None].expand(-1, 64), x[a], "amax"
            )
            hit = scatter(w[:, None], r, n * 64) > 0
            t = self.pool(
                torch.cat([weighted(x[a], r, n * 64, w), torch.where(hit, peak, 0.0), hit.to(x)], 1)
            )
            t = t.reshape(n, 64, 64)
        scale, bias = self.scale(ctx).chunk(2, 1)
        t = t * (1 + scale[:, None]) + bias[:, None]
        for layer in self.regions:
            q = layer.norm(t)
            mask = layer.bias(layer.index).permute(2, 0, 1).repeat(n, 1, 1)
            t = t + layer.attention(q, q, q, attn_mask=mask, need_weights=False)[0]
            t = t + layer.ff(t)
        out = self.head(torch.cat([t.mean(1), t.amax(1)], 1))
        if self.kind == "G":
            x = self.rounds[2](x + weighted(t.flatten(0, 1)[r], a, len(x), w), m)
            owner = m["owner"]
            mx = x.new_full((n, 64), -torch.inf).scatter_reduce_(
                0, owner[:, None].expand(-1, 64), x, "amax"
            )
            out = out + self.finish(
                torch.cat([weighted(x, owner, n, torch.ones_like(x[:, 0])), mx], 1)
            )
        return out


class Columns(nn.Module):
    def __init__(self, x):
        super().__init__()
        n = x.shape[1]
        z = np.sign(x) * np.log1p(abs(x))
        bounds = np.zeros((n, 9), np.float32)
        valid = np.zeros((n, 8), bool)
        for j, v in enumerate(x.T):
            b = np.unique(np.quantile(v, np.linspace(0, 1, 9)))
            bounds[j, : len(b)] = b
            valid[j, : len(b) - 1] = True
        for k, v in dict(
            mean=z.mean(0),
            sd=z.std(0).clip(min=1e-4),
            bounds=bounds,
            valid=valid,
            binary=((x == 0) | (x == 1)).all(0),
            active=np.ptp(x, axis=0) > 0,
        ).items():
            self.register_buffer(k, torch.as_tensor(v))
        self.w = nn.Parameter(torch.randn(n, 9, 4) / 3)
        self.bias = nn.Parameter(torch.zeros(n, 4))

    def forward(self, x):
        bins = ((x[:, :, None] - self.bounds[:, :-1]) / self.bounds.diff().clamp_min(1e-8)).clamp(
            0, 1
        )
        bins = bins * (self.valid & ~self.binary[:, None])
        tail = torch.where(self.binary, x, ((signed(x) - self.mean) / self.sd).clamp(-10, 10))
        z = torch.cat([bins, tail.unsqueeze(-1)], 2)
        return (
            (torch.einsum("bnj,njk->bnk", z, self.w) + self.bias) * self.active[:, None]
        ).flatten(1)


class Ensemble(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.linear = nn.Linear(a, b, bias=False)
        self.inp = nn.Parameter(torch.randint(2, (4, a)).float() * 2 - 1)
        self.out = nn.Parameter(torch.ones(4, b))
        self.bias = nn.Parameter(torch.zeros(4, b))

    def forward(self, x):
        return self.linear(x * self.inp) * self.out + self.bias


class Model(nn.Module):
    def __init__(self, kind, tier, fit):
        super().__init__()
        if kind not in ("C", "G", "N") or tier not in ("A", "B"):
            raise ValueError((kind, tier))
        self.kind, self.tier = kind, tier
        fit = fit.astype(np.float32)
        ctx = np.sign(fit[:, -9:]) * np.log1p(abs(fit[:, -9:]))
        self.register_buffer("mean", torch.tensor(ctx.mean(0)))
        self.register_buffer("sd", torch.tensor(ctx.std(0).clip(min=1e-4)))
        numeric = kind == "N" or tier == "B"
        self.columns = Columns(fit) if numeric else None
        self.first = Ensemble(4 * fit.shape[1] if numeric else 73, 128)
        self.head = nn.Sequential(
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            Ensemble(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            Ensemble(128, 4),
        )
        if kind != "N":
            self.encoder = Encoder(kind)
            if tier == "B":
                self.extra = nn.Linear(73, 128, bias=False)
                nn.init.xavier_uniform_(self.extra.weight, gain=0.1)

    def forward(self, x, m=None, spatial=None, bypass=False, return_map=False):
        ctx = ((signed(x[:, -9:]) - self.mean) / self.sd).clamp(-10, 10)
        if self.kind != "N" and not bypass:
            if spatial is None:
                spatial = self.encoder(m, ctx)
            branch = torch.cat([spatial, ctx], 1)
        a = self.first((self.columns(x) if self.columns is not None else branch)[:, None])
        if self.tier == "B" and self.kind != "N" and not bypass:
            a = a + self.extra(branch)[:, None]
        pred = self.head(a)
        return (pred, spatial) if return_map else pred


def pack(maps, kind, device):
    if kind == "N":
        return None
    keys = (
        ("pixel", "image")
        if kind == "C"
        else ("arc", "edge", "src", "dst", "road", "region", "length")
    )
    parts = {k: [] for k in keys}
    offset = 0
    for j, m in enumerate(maps):
        for key in keys:
            x = m[key]
            if key in ("src", "dst", "road"):
                x = x + offset
            if key == "region":
                x = x + 64 * j
            if key == "pixel":
                x = x + 65536 * j
            parts[key].append(x)
        if kind == "G":
            parts.setdefault("owner", []).append(np.full(len(m["arc"]), j, dtype=np.int64))
            offset += len(m["arc"])
    return {
        k: torch.as_tensor(
            np.concatenate(v),
            device=device,
            dtype=torch.float32 if v[0].dtype.kind == "f" else torch.long,
        )
        for k, v in parts.items()
    }
