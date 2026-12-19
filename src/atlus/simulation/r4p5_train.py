"""Pass-based learning with atomic full-state recovery and fit-only transforms."""

import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from .r4p5_data import encode, stopping, duration, sha
from .r4p5_models import Model, pack


def cache(panel):
    keys = ["pixel", "image", "arc", "src", "dst", "edge", "road", "region", "length"]
    out = []
    for path in panel.paths:
        with np.load(path) as z:
            out.append({k: z[k] for k in keys})
    return out


def checkpoint(folder, model, opt, state):
    data = dict(
        model=model.state_dict(),
        opt=opt.state_dict(),
        state=state,
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )
    tmp = folder / "saving.tmp"
    torch.save(data, tmp)
    dst = folder / f"{state['step']:08d}-{sha(tmp)}.pt"
    tmp.replace(dst)
    if sha(dst) != dst.stem.split("-")[-1]:
        raise IOError("Checkpoint hash")
    files = sorted(folder.glob("*.pt"), reverse=True)
    valid = [p for p in files if sha(p) == p.stem.split("-")[-1]]
    for p in valid[2:]:
        p.unlink()
    return dst


def restore(folder, model, opt, signature):
    files = sorted(folder.glob("*.pt"), reverse=True)
    for p in files:
        if sha(p) != p.stem.split("-")[-1]:
            continue
        saved = torch.load(p, map_location="cpu", weights_only=True)
        if saved["state"]["signature"] != signature:
            raise ValueError("Incompatible checkpoint")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["cpu"])
        if saved["gpu"]:
            torch.cuda.set_rng_state_all(saved["gpu"])
        return saved["state"]
    if files:
        raise IOError("No verified recovery state")
    return dict(
        signature=signature,
        step=0,
        epoch=0,
        cursor=0,
        total=0.0,
        elapsed=0.0,
        best=0,
        score=None,
        curve=[],
        passes=[],
        done="",
        seconds=[],
        best_weights=None,
    )


def decision(curve, epoch):
    if epoch < 32:
        return ""
    best = min(curve, key=lambda x: x[1])[0]
    if epoch >= 80:
        return "extended cap"
    if epoch >= 64:
        if epoch == 64 and not (
            best > 56 and min(v for _, v in curve) <= 0.99 * min(v for e, v in curve if e <= 52)
        ):
            return "budget-limited" if best > 56 else "cap"
        return ""
    if min(v for _, v in curve) > 0.995 * min(v for e, v in curve if e <= epoch - 12):
        return "plateau"
    return ""


def optimizer(model):
    decay, plain = [], []
    for name, p in model.named_parameters():
        (plain if p.ndim < 2 or name.endswith("bias") else decay).append(p)
    return torch.optim.AdamW(
        [dict(params=decay, weight_decay=0.01), dict(params=plain, weight_decay=0.0)], lr=0.0006
    )


def predict(model, x, maps, ids, device):
    model.eval()
    preds = []
    branches = []
    with torch.no_grad():
        for start in range(0, len(ids), 8):
            idx = ids[start : start + 8]
            m = pack([maps[i] for i in idx], model.kind, device)
            v, sp = model(x[idx], m, return_map=True)
            preds.append(v.cpu().numpy())
            if sp is not None:
                branches.append(sp.cpu().numpy())
    members = np.concatenate(preds)
    result = dict(ids=ids, raw=members.mean(1), spread=members.std(1))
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
        for n in ("r4p5_train", "r4p5_data", "r4p5_models", "r4b_models")
    ]
    torch.manual_seed(seed)
    model = Model(kind, tier, panel.x[tier][ids]).to(device)
    opt = optimizer(model)
    st = restore(folder, model, opt, sig)

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    x = tensor(panel.x[tier])
    y = tensor(encode(panel.y, panel.b[tier]))
    w = np.zeros(panel.n)
    w[ids] = panel.weights(ids, True) * len(ids)
    w = tensor(w)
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
        loss_sum = tensor(st["total"])
        norms = {}
        for i in range(st["cursor"], len(ids), 16):
            batch = order[i : i + 16]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(batch), 4):
                idx = batch[j : j + 4]
                m = pack([maps[k] for k in idx], kind, device)
                pred = model(x[idx], m)
                loss = ((pred - y[idx, None]).square().sum(2).mean(1) * w[idx]).sum() / 16
                loss.backward()
                loss_sum += loss.detach() * 16
            if i == 0:
                for name in ["encoder", "columns", "extra", "head"]:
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
                st.update(total=loss_sum.item(), elapsed=st["elapsed"] + time.monotonic() - start)
                publish(checkpoint(folder, model, opt, st), st)
                start = last = time.monotonic()
        st["passes"].append(dict(train=loss_sum.item() / len(ids), lr=lr, norms=norms))
        st.update(epoch=epoch, cursor=0, total=0.0)
        if fold and epoch % 2 == 0:
            raw = predict(model, x, maps, stop, device)["raw"]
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
    if fold:
        np.savez(folder / "predictions.npz", **predict(model, x, maps, test, device))
    path = folder / "history.json"
    temp = folder / "history.tmp"
    temp.write_text(
        json.dumps({k: v for k, v in st.items() if k != "best_weights"}, allow_nan=False)
    )
    temp.replace(path)
    return folder
