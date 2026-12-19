"""Post-fit localization of Q sensitivity. Never fit parameters or select checkpoints here."""

import json
import numpy as np
import torch
from .p7_verify import load_fit
from .p7_models import pack, propagate
from .p7_train import cache
from .p7_evaluate import ROOT, Panel, folder, bank_view, decode


def rms(x):
    return float(x.square().mean().sqrt())


@torch.inference_mode()
def inspect(model, x, m, base):
    # One graph. Hold every feature, learned weight and context fixed across interventions.
    pressure = model.pressure
    values = {}

    def record(k):
        def hook(module, args, out):
            values[k] = out

        return hook

    hooks = [
        module.register_forward_hook(record(k))
        for module, k in [
            (pressure.local, "local"),
            (pressure.movement, "move"),
            (pressure.gru, "gru"),
            (pressure, "branch"),
            (model.encoder, "spatial"),
            (model.first, "numerical"),
        ]
    ]
    try:
        pred, sp, trajectory = model(x, m, return_map=True)
    finally:
        for handle in hooks:
            handle.remove()

    def points(raw):
        return decode(raw.mean(1).numpy()[:, :4], base, np.ones(1))[0, 1, 0] * 100

    def head(spatial):
        return super(type(model), model).forward(x, m, spatial=spatial)

    p = values["local"][:, :, 16].sigmoid() * m["ready"]
    gates = values["move"].squeeze(-1).sigmoid()
    i, j = m["upstream"], m["downstream"]
    weight = m["gate"][:, :, 0] * gates
    down = propagate(p, i, j, weight, "Q")
    self_only = propagate(p, i, j, weight, "L")
    blank = values["spatial"]
    branch = values["branch"][0]
    torch.testing.assert_close(sp, blank + branch)
    reference = points(pred)

    def gap(mode, scale):
        pressure.kind = mode
        pressure.strength = scale
        block, curve = pressure(m, 1)
        return (
            abs(points(head(blank + block)) - reference),
            rms(block - branch),
            rms(curve - trajectory) * 100,
        )

    self_gap, self_delta, self_time = gap("L", 1.0)
    zero_gap, zero_delta, zero_time = gap("Q", 0.0)
    pressure.strength = 1.0
    logits = model.extra(torch.cat([branch, x.new_zeros(1, 9)], 1))
    return dict(
        active=float(m["ready"].mean()),
        p=rms(p),
        gate=float(gates.mean()),
        pressure_change=rms(down[-1] - self_only[-1]),
        propagation=rms(down[-1] - p),
        gru_rms=rms(values["gru"][0]),
        branch_rms=rms(branch),
        base_spatial_rms=rms(blank),
        self_branch_delta=self_delta,
        zero_branch_delta=zero_delta,
        self_time_delta_pp=self_time,
        zero_time_delta_pp=zero_time,
        branch_logit_rms=rms(logits),
        numerical_rms=rms(values["numerical"]),
        self_service_delta=self_gap,
        zero_service_delta=zero_gap,
        no_branch_service_delta=abs(points(head(blank)) - reference),
        no_spatial_service_delta=abs(points(head(torch.zeros_like(blank))) - reference),
    )


def run():
    torch.set_num_threads(2)
    p = Panel()
    maps = cache(p)
    bank_view(p, slice(2, None))
    details = []
    for f in (1, 2, 3):
        path = folder("Q", f)
        if not (path / "history.json").exists():
            continue
        model, _ = load_fit(path)
        ids = p.split(f)[2]
        with np.load(path / "predictions.npz") as saved:
            base = p.b["B"][ids]
            yy = decode(saved["raw"], base, p.profile[ids])
            ll = decode(saved["local"], base, p.profile[ids])
        for n in np.flatnonzero(p.real[ids]):
            idx = ids[n]
            m = pack([maps[idx]], "Q", "cpu")
            x = torch.as_tensor(p.x["B"][idx : idx + 1], dtype=torch.float32)
            row = inspect(model, x, m, p.b["B"][idx : idx + 1])
            np.testing.assert_allclose(
                row["self_service_delta"], abs(yy[n, 1, 0] - ll[n, 1, 0]) * 100, atol=0.0001
            )
            details.append(dict(key=p.rows[idx]["key"], group=p.group[idx], fold=f, **row))
    if not details:
        return
    cols = list(details[0])[3:]
    groups = sorted({r["group"] for r in details})
    table = np.array([[r[k] for k in cols] for r in details])
    mean = np.mean([table[[r["group"] == g for r in details]].mean(0) for g in groups], 0)
    report = dict(
        cities=len(groups), districts=len(details), mean=dict(zip(cols, mean)), rows=details
    )
    (ROOT / "signal.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print(len(groups), {k: round(v, 7) for k, v in zip(cols, mean)}, flush=True)


if __name__ == "__main__":
    run()
