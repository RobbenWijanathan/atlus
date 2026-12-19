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
            self.cnn.stages[0][0] = nn.Conv2d(32, 32, 4, stride=4)
        else:
            self.arc = nn.Linear(24, 64)
            self.rounds = nn.ModuleList(Round() for _ in range(3))
            for layer in self.rounds:
                for side in (layer.pred, layer.succ):
                    side.edge = nn.Linear(8, 132)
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
            z = ctx.new_zeros(n * 65536, 32)
            z[m["pixel"]] = signed(m["image"])
            z = z.view(n, 256, 256, 32).permute(0, 3, 1, 2)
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


from .r4p5_models import Columns, Ensemble, pack


class Model(nn.Module):
    def __init__(self, kind, tier, fit):
        super().__init__()
        if tier != "B" or kind not in ("N", "G", "C") or fit.shape[1] != 280:
            raise ValueError("Phase 6 model schema")
        self.kind, self.tier = kind, tier
        fit = fit.astype("f")
        ctx = np.sign(fit[:, -9:]) * np.log1p(abs(fit[:, -9:]))
        self.register_buffer("mean", torch.tensor(ctx.mean(0)))
        self.register_buffer("sd", torch.tensor(ctx.std(0).clip(min=1e-4)))
        self.columns = Columns(fit)
        self.first = Ensemble(1120, 128)
        self.head = nn.Sequential(
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            Ensemble(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.score = Ensemble(128, 4)
        self.risk = Ensemble(128, 2)
        if kind != "N":
            self.encoder = Encoder(kind)
            self.extra = nn.Linear(73, 128, bias=False)
            nn.init.xavier_uniform_(self.extra.weight, gain=0.1)

    def forward(self, x, m=None, spatial=None, bypass=False, return_map=False):
        a = self.first(self.columns(x)[:, None])
        if self.kind != "N":
            ctx = ((signed(x[:, -9:]) - self.mean) / self.sd).clamp(-10, 10)
            if bypass:
                spatial = x.new_zeros(len(x), 64)
            elif spatial is None:
                spatial = self.encoder(m, ctx)
            a = a + self.extra(torch.cat([spatial, ctx], 1))[:, None]
        h = self.head(a)
        pred = torch.cat([self.score(h), self.risk(h)], 2)
        return (pred, spatial) if return_map else pred
