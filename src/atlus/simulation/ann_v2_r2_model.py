"""R2 road-only factorial. Inputs are the frozen R1 feature arrays."""

import torch
from torch import nn

from .ann_v2_fast import combine, move
from .ann_v2_models import Predictor, WIDTH, mlp, pool

CELLS = ("00", "10", "01", "11")


def copies(x, loads):
    """Load-major disjoint graphs. Never scale the reference pool or summary."""
    count = len(loads)
    roads, turns = len(x["road"]), len(x["turn"])
    idx = torch.arange(count, device=loads.device)[:, None, None]
    shifts = idx * turns
    offsets = torch.cat((shifts, shifts, torch.zeros_like(shifts)), -1)
    return dict(
        movement=(x["movement"] + idx * roads).flatten(0, 1),
        conflicts=(x["conflicts"] + offsets).flatten(0, 1),
    )


class RoadModel(Predictor):
    def __init__(self, cell, stats):
        if cell not in CELLS:
            raise ValueError("Unknown R2 cell")
        # The entire base including the prediction head initializes before B.
        super().__init__("road", stats)
        self.cell = cell
        if cell[1] == "1":
            self.halt = nn.Sequential(mlp(WIDTH + 2, 32), nn.Linear(32, 1), nn.Sigmoid())

    def encode(self, x, loads):
        if self.cell[0] == "0":
            h = self.road(self.norm("road", x))
            t = self.turn(self.norm("turn", x))
            return self.propagate(x, h, t)[None], t[None]
        graph = copies(x, loads)
        for k in ("road", "turn"):
            raw = x[k]
            # Only the final column is planned volume, in both schemas.
            scaled = raw.repeat(len(loads), 1)
            scaled[:, -1] = (loads[:, :1] * raw[:, -1]).flatten()
            graph[k] = scaled
        t = self.turn(self.norm("turn", graph))
        h = self.propagate(graph, self.road(self.norm("road", graph)), t)
        return h.reshape(len(loads), -1, WIDTH), t.reshape(len(loads), -1, WIDTH)

    def forward(self, x, start=0, stop=4, *, auxiliary=True):
        """Return [policy, load, endpoint] and optional per-policy [load, road]."""
        if not 0 <= start < stop <= 4:
            raise ValueError("Invalid load range")
        loads = self.demand[start:stop]
        h, t = self.encode(x, loads)
        parts = [self.summary(self.norm("summary", x))]
        if len(set(x["roads"])) == 1:
            n, r = len(x["roads"]), x["roads"][0]
            z = h.reshape(len(h), n, r, WIDTH)

            def weighted(col):
                w = x["road"][:, col].reshape(n, r, 1)
                return (z * w).sum(2) / w.sum(1).clamp_min(1e-8)

            pools = [weighted(0), z.amax(2), weighted(-1)]
        else:
            chunks = list(zip(h.split(x["roads"], 1), x["road"].split(x["roads"])))

            def weighted(col):
                return torch.stack(
                    [torch.stack([pool(u, r[:, col]) for u in z]) for z, r in chunks], 1
                )

            pools = [weighted(0), torch.stack([z.amax(1) for z, _ in chunks], 1), weighted(-1)]
        pools.append(torch.stack([v.sum(1) / max(1, v.size(1)) for v in t.split(x["turns"], 1)], 1))
        n = len(parts[0])
        state = torch.cat(
            [
                parts[0].expand(len(loads), -1, -1),
                *[v.expand(len(loads), -1, -1) for v in pools],
                loads[:, None, :].expand(-1, n, -1),
            ],
            -1,
        )
        y = self.head(state.transpose(0, 1).contiguous())
        local = None
        if auxiliary and hasattr(self, "halt"):
            vec = torch.cat(
                [h.expand(len(loads), -1, -1), loads[:, None, :].expand(-1, h.size(1), -1)], -1
            )
            local = self.halt(vec).squeeze(-1).split(x["roads"], 1)
        return y, local


@torch.inference_mode()
def predict_map(model, items, *, auxiliary=False):
    """One drawing. No outcomes or telemetry required, including in cells 01 and 11."""
    model.eval()
    graph = move(combine(items, "road"), model.demand.device)
    # Bound inference memory for large drawings.
    step = 1 if model.cell[0] == "1" else 4
    blocks = [model(graph, j, j + step, auxiliary=auxiliary) for j in range(0, 4, step)]
    y = torch.cat([v for v, _ in blocks], 1)
    h = None if blocks[0][1] is None else torch.cat([torch.stack(a) for _, a in blocks], 1)
    return y, h
