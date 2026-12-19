"""Development-only frozen representation diagnostics, see r4_phase7_probe.md."""

import json
import numpy as np
import torch
from .p7_verify import load_fit
from .p7_models import pack, propagate
from .p7_evaluate import ROOT, Panel, folder, draws, old


@torch.inference_mode()
def readouts(model, m):
    activations = {}

    def hook(k):
        def save(module, args, out):
            activations[k] = out

        return save

    net = model.pressure
    handles = [
        layer.register_forward_hook(hook(k))
        for layer, k in [(net.local, "local"), (net.movement, "move"), (net.gru, "gru")]
    ]
    try:
        net(m, 1)
    finally:
        for h in handles:
            h.remove()

    def stats(x):
        w = m["route"] / m["route"].sum()
        mean = w @ x
        sd = (w @ ((x - mean) ** 2)).sqrt()
        return torch.cat((mean, sd, x.amax(0))).numpy()

    p = activations["local"][:, :, 16].sigmoid() * m["ready"]
    gates = activations["move"].squeeze(-1).sigmoid() * m["gate"][:, :, 0]
    out = {"local": stats(p), "gru": activations["gru"][0][0, -1].numpy()}
    for k in "LQ":
        r = propagate(p, m["upstream"], m["downstream"], gates, k)[-1]
        out[k] = np.r_[out["local"], stats(r - p)]
    return out


def ridge(blocks, y, w):
    # Fit rows first, held-out rows second. Cholesky-equivalent normal equations with positive ridge.
    w = w / w.sum()
    n = len(w)
    features = []
    for x in blocks:
        x = np.array(x, float)
        centered = x - w @ x[:n]
        std = np.sqrt(w @ (centered[:n] ** 2))
        features.append(
            np.divide(centered, std, out=np.zeros_like(x), where=std > 1e-8) / np.sqrt(x.shape[1])
        )
    x = np.column_stack(features)
    mu = w @ y
    z = x[:n].T * w
    coef = np.linalg.solve(z @ x[:n] + 0.1 * np.eye(x.shape[1]), z @ (y - mu))
    return mu + x[n:] @ coef


def run():
    torch.set_num_threads(2)
    p = Panel()
    records = []
    for f in (1, 2, 3):
        fit, stop, test = p.split(f)
        fit, test = [sel[p.real[sel]] for sel in (fit, test)]
        model, _ = load_fit(folder("Q", f))
        ids = np.r_[fit, test]
        raw = []
        for i in ids:
            with np.load(p.paths[i]) as x:
                raw.append(readouts(model, pack([dict(x)], "Q", "cpu")))
        blocks = {k: np.stack([r[k] for r in raw]) for k in raw[0]}
        base = np.c_[p.b["B"][ids], [p.rows[i]["width"] for i in ids]]
        target = np.c_[100 * (p.y[fit, 1, 0] - p.b["B"][fit, 0]), p.risk[fit, 1]]
        w = p.weights(fit)
        pred = {"base": ridge([base], target, w)}
        for k, x in blocks.items():
            pred[k] = ridge([base, x], target, w)
        for j, i in enumerate(test):
            row = p.rows[i]
            service = 100 * np.mean(np.array(row["repeat_y"])[2:, 1, 0])
            events = np.array(row["repeat_risk"])[2:, 1]
            results = {}
            for k in [*pred, "prior"]:
                value = pred[k][j] if k != "prior" else w @ target
                score = 100 * p.b["B"][i, 0] + value[0]
                q = value[1]
                results[k] = [
                    abs(np.clip(score, 0, 100) - service),
                    np.mean((np.clip(q, 0, 1) - events) ** 2),
                    abs(score - service),
                    np.mean((q - events) ** 2),
                ]
            records.append(dict(key=row["key"], group=row["group"], fold=f, metrics=results))
    assert len(records) == len({x["key"] for x in records}) == 57
    names = sorted({r["group"] for r in records})
    boot = draws(p, names)
    metrics = list(records[0]["metrics"])
    by = {
        k: np.array(
            [np.mean([r["metrics"][k] for r in records if r["group"] == g], axis=0) for g in names]
        )
        for k in metrics
    }
    out = dict(
        columns=["MAE", "H_Brier", "raw_MAE", "raw_H_Brier"],
        summary={k: v.mean(0).tolist() for k, v in by.items()},
        gains={},
        districts=records,
    )
    for k in metrics:
        if k != "Q":
            out["gains"][k + "-Q"] = [old.interval(x, boot) for x in (by[k] - by["Q"]).T]
    (ROOT / "probe.json").write_text(json.dumps(out, allow_nan=False, indent=2))
    print(out["summary"], out["gains"]["L-Q"][:2])


if __name__ == "__main__":
    run()
