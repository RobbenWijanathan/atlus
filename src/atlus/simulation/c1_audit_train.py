"""Matched historical primary fits on the local GPU. Never updates a C1 production job."""

import math, time
import numpy as np
import torch
from pathlib import Path
from .c1_audit import OUT, read, sha, store, Panel, FOLDS
from .c1_net import Network, pack
from .r4p6_train import optimizer, decision


def primary(p):
    original = p.split

    def split(f):
        train, stop, test = original(f)
        return train[p.profile[train]], stop, test[p.profile[test]]

    p.split = split
    return p


def maps(p):
    doc = read(OUT / "maps.json")
    if doc["panel"] != p.signature:
        raise ValueError("Changed panel")
    out = {}
    for i in np.flatnonzero(p.profile):
        path = OUT / "maps" / f"{i}.npz"
        if sha(path) != doc["files"][str(i)]:
            raise ValueError("Map mismatch")
        with np.load(path) as z:
            out[i] = dict(z)
    return out


def offsets(base):
    # C1 predicts service as completion times conditional utility.
    u = base[:, 0] / base[:, 1].clamp_min(1e-6)
    return torch.logit(torch.stack([u, base[:, 1]], 1).clamp(0.02, 0.98))


def fit(p, graphs, f, name):
    start = time.monotonic()
    train, stop, test = p.split(f)
    torch.manual_seed(71)
    model = Network("G").cuda()
    opt = optimizer(model)
    device = "cuda"
    y = torch.tensor(p.y, dtype=torch.float32, device=device)
    b = offsets(torch.tensor(p.b["B"], device=device, dtype=torch.float32))
    ctx = torch.tensor(
        [
            [[r["width"] ** 2, n, n / r["width"] ** 2, 1, 0, 0, 0] for n in (125, 2000)]
            for r in p.rows
        ],
        device=device,
        dtype=torch.float32,
    )
    w = np.zeros(len(p.rows))
    w[train] = p.weights(train, True) * len(train)
    weight = torch.tensor(w, device=device, dtype=torch.float32)
    owner = torch.arange(16, device=device).repeat_interleave(2)
    # A constant per-example shift before the two sigmoids. No trainable parameters added.
    shift = None
    if name == "anchored":
        model.head.register_forward_hook(lambda module, args, output: output + shift)

    def batch(idx):
        nonlocal shift
        m = pack([graphs[i] for i in idx], "G", device)
        shift = b[idx].repeat_interleave(2, dim=0)
        return model(m, ctx[idx].flatten(0, 1), owner[: 2 * len(idx)]).view(-1, 2, 2)

    @torch.no_grad()
    def predict(ids):
        model.eval()
        return torch.cat([batch(ids[s : s + 16]) for s in range(0, len(ids), 16)]).cpu().numpy()

    path = OUT / f"{name}-{f}.pt"
    sig = [
        p.signature,
        sha(OUT / "maps.json"),
        sha(Path(__file__)),
        sha(Path(__file__).with_name("c1_net.py")),
        name,
        f,
    ]
    curve = []
    done = ""
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["signature"] != sig:
            raise ValueError("Incompatible recovery")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        curve, best, done = state["curve"], state["best"], state["done"]
    while not done:
        epoch = 2 * len(curve) + 1
        for e in [epoch, epoch + 1]:
            torch.manual_seed(71 + 1009 * e)
            model.train()
            lr = (
                0.0006 * e / 3
                if e <= 3
                else 0.00003 + 0.000285 * (1 + math.cos(math.pi * min(61, e - 3) / 61))
            )
            for g in opt.param_groups:
                g["lr"] = lr
            ids = np.random.default_rng([71, e, f]).permutation(train)
            for j in range(0, len(ids), 16):
                idx = ids[j : j + 16]
                opt.zero_grad(set_to_none=True)
                pred = batch(idx)
                loss = (((pred - y[idx]) ** 2).sum((1, 2)) * weight[idx]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        score = p.score(stop, predict(stop))
        if not curve or score < min(x[1] for x in curve):
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        curve.append([e, float(score)])
        done = decision(curve, e)
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                signature=sig,
                curve=curve,
                best=best,
                model=model.state_dict(),
                opt=opt.state_dict(),
                done=done,
            ),
            tmp,
        )
        tmp.replace(path)
        print(name, f, e, round(score, 3), round(time.monotonic() - start, 1), done, flush=True)
    model.load_state_dict(best)
    store(p, name, f, test, predict(test), curve=curve, done=done, weights=sha(path))


def old(p, f, graphs):
    from .p7_train import fit as train
    from .p7_data import decode

    root = train(p, graphs, OUT / "primary", "B", "G", f, 71, "cuda")
    with np.load(root / "predictions.npz") as z:
        ids = z["ids"]
        pred = decode(z["raw"], p.b["B"][ids], p.profile[ids])
    store(p, "legacy", f, ids, pred, best=read(root / "history.json")["best"])


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(torch.cuda.get_device_name(), flush=True)
    p = primary(Panel())
    if "legacy" in sys.argv:
        graphs = {}
        for i in np.flatnonzero(p.profile):
            with np.load(p.paths[i]) as z:
                graphs[i] = {
                    k: z[k] for k in ("arc", "edge", "src", "dst", "length", "road", "region")
                }
        for f in FOLDS:
            old(p, f, graphs)
    else:
        graphs = maps(p)
        for f in FOLDS:
            for name in ("direct", "anchored"):
                fit(p, graphs, f, name)
