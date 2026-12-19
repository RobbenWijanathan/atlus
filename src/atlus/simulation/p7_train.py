"""Phase 7 locked fits. Shared recovery, optimization and stopping with Phase 6B."""

import json
import math
import time
import hashlib
from pathlib import Path
import numpy as np
import torch
from .r4p5_data import encode, decode, stopping, duration, sha
from .r4p6_train import optimizer, restore, checkpoint, decision, components
from .p7_models import Model, pack


def cache(panel):
    out = []
    for path in panel.paths:
        with np.load(path) as z:
            out.append({k: z[k] for k in z.files if k not in ("common", "table")})
    return out


def predict(model, x, maps, ids, device):
    model.eval()
    series = []
    preds = []
    branches = []
    with torch.no_grad():
        for start in range(0, len(ids), 8):
            idx = ids[start : start + 8]
            m = pack([maps[i] for i in idx], model.kind, device)
            v, sp, seq = model(x[idx], m, return_map=True)
            preds.append(v.cpu().numpy())
            series.append(seq.cpu().numpy())
            if sp is not None:
                branches.append(sp.cpu().numpy())
    members = np.concatenate(preds)
    result = dict(
        ids=ids,
        raw=members[:, :, :4].mean(1),
        risk=members[:, :, 4:].mean(1),
        spread=members.std(1),
    )
    result["time"] = np.concatenate(series)
    if not np.isfinite(members).all() or not np.isfinite(result["time"]).all():
        raise ValueError("Nonfinite predictions")
    if branches:
        result["spatial"] = np.concatenate(branches)
        if model.tier == "B":
            with torch.no_grad():
                result["bypass"] = model(x[ids], bypass=True).mean(1).cpu().numpy()
    return result


def fit(panel, maps, root, tier, kind, fold, seed, device, publish=lambda *a: None):
    ids, stop, test = panel.split(fold)
    cap = 80 if fold else duration(root, kind, tier)
    task = f"{tier}{kind}{fold}-{seed}"
    folder = root / task
    folder.mkdir(parents=True, exist_ok=True)
    sig = [panel.signature, task, cap] + [
        sha(Path(__file__).with_name(n + ".py"))
        for n in (
            "p7_train",
            "p7_models",
            "p7_data",
            "r4p6_train",
            "r4p5_data",
            "r4p6_data",
            "r4p6_models",
            "r4p5_models",
            "r4b_models",
        )
    ]
    sig.extend([str(torch.__version__), np.__version__, str(device), "fp32"])
    torch.manual_seed(seed)
    model = Model(kind, tier, panel.x[tier][ids]).to(device)
    init = hashlib.sha256(
        b"".join(a.detach().cpu().numpy().tobytes() for a in model.state_dict().values())
    ).hexdigest()
    opt = optimizer(model)
    st = restore(folder, model, opt, sig)
    if st.setdefault("init", init) != init:
        raise ValueError("Changed initialization")

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    x = tensor(panel.x[tier])
    y = tensor(encode(panel.y, panel.b[tier]))
    w = np.zeros(panel.n)
    w[ids] = panel.weights(ids, True) * len(ids)
    w = tensor(w)
    risk = tensor(panel.risk)
    v = np.zeros(panel.n)
    v[ids] = panel.risk_weights(ids) * len(ids)
    v = tensor(v)
    coeff = tensor([1.0, 0.04, 0.0 if kind == "G" else 0.04])
    target = tensor(panel.time)
    last = time.monotonic()
    while not st["done"]:
        start = time.monotonic()
        epoch = st["epoch"] + 1
        model.train()
        order = np.random.default_rng([seed, epoch, fold]).permutation(ids)
        lr = (
            0.0006 * epoch / 3
            if epoch <= 3
            else 0.00003 + 0.000285 * (1 + math.cos(math.pi * min(61, epoch - 3) / 61))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = tensor(st["total"] or [0.0, 0.0, 0.0])
        norms = {}
        for i in range(st["cursor"], len(ids), 16):
            batch = order[i : i + 16]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(batch), 4):
                idx = batch[j : j + 4]
                m = pack([maps[k] for k in idx], kind, device)
                pred, sp, seq = model(x[idx], m, return_map=True)
                if i == j == 0 and sp is not None:
                    norms["map_activation"] = float(sp.detach().norm(dim=1).mean())
                parts = components(pred, y[idx], risk[idx], w[idx], v[idx])
                aux = (((seq - target[idx]).square().mean((1, 2))) * v[idx]).sum()
                parts = torch.cat([parts, aux.view(1)])
                loss = (parts @ coeff) / len(batch)
                loss.backward()
                loss_sum += parts.detach()
            if i == 0:
                for name in ["encoder", "columns", "extra", "head", "pressure"]:
                    params = (
                        [
                            p.grad.detach().norm()
                            for p in getattr(model, name).parameters()
                            if p.grad is not None
                        ]
                        if getattr(model, name, None) is not None
                        else []
                    )
                    if params:
                        norms[name] = float(torch.stack(params).norm())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            st["step"] += 1
            st["cursor"] = i + len(batch)
            if time.monotonic() - last > 230 and st["cursor"] < len(order):
                st.update(total=loss_sum.tolist(), elapsed=st["elapsed"] + time.monotonic() - start)
                publish(checkpoint(folder, model, opt, st), st)
                start = last = time.monotonic()
        st["passes"].append(
            dict(
                train=float(loss_sum @ coeff) / len(ids),
                components=(loss_sum / len(ids)).tolist(),
                lr=lr,
                norms=norms,
            )
        )
        st.update(epoch=epoch, cursor=0, total=0.0)
        if fold and epoch % 2 == 0:
            val = predict(model, x, maps, stop, device)
            raw = val["raw"]
            q = val["risk"].clip(0, 1)
            z = panel.risk[stop]
            st["passes"][-1].update(
                raw_score=panel.score(
                    stop, decode(raw, panel.b[tier][stop], panel.profile[stop], False)
                ),
                brier=(panel.weights(stop) @ ((q - z) ** 2 + z * (1 - z))).tolist(),
            )
            score = stopping(panel, stop, raw, tier)
            st["curve"].append([epoch, score])
            if st["score"] is None or score < st["score"]:
                st.update(
                    best=epoch,
                    score=score,
                    best_weights={
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    },
                )
            st["done"] = decision(st["curve"], epoch)
        elif not fold and epoch == cap:
            st.update(
                best=epoch,
                done="fixed refit",
                best_weights={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            )
        st["seconds"].append(time.monotonic() - start + st["elapsed"])
        st["elapsed"] = 0.0
        if epoch % 2 == 0 or st["done"] or time.monotonic() - last > 230:
            publish(checkpoint(folder, model, opt, st), st)
            last = time.monotonic()
    model.load_state_dict(st["best_weights"])
    sample = test if fold else ids[:4]
    result = predict(model, x, maps, sample, device)
    cpu = Model(kind, tier, panel.x[tier][ids])
    cpu.load_state_dict(st["best_weights"])
    replay = predict(cpu, x.cpu(), maps, sample[:4], "cpu")
    for key in ("raw", "risk", "time"):
        np.testing.assert_allclose(replay[key], result[key][:4], atol=2e-4, rtol=2e-4)
    if kind == "Q" and fold:
        for name, mode, strength in [("local", "L", 1.0), ("zero", "Q", 0.0)]:
            model.pressure.kind = mode
            model.pressure.strength = strength
            result[name] = predict(model, x, maps, sample, device)["raw"]
    if fold:
        np.savez(folder / "predictions.npz", **result)
        st["predictions"] = sha(folder / "predictions.npz")
    st["replay"] = replay["raw"].tolist()
    path = folder / "history.json"
    temp = folder / "history.tmp"
    temp.write_text(
        json.dumps({k: v for k, v in st.items() if k != "best_weights"}, allow_nan=False)
    )
    temp.replace(path)
    return folder
