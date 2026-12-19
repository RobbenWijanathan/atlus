"""Real-only, grouped road supervision test. Independent of Phase 7 checkpoints."""

import json
import time
import math
import hashlib
import os
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from torch import nn
from .p7_data import Panel, ROOT, sha, encode, decode
from .r4p6_train import restore, checkpoint
from .p7_traces import OUT, read

DEST = OUT / "road"
SEEDS = (71, 173, 317)
DESIGN = Path("dataset/reports/mobility_data_pilot/r4_phase8b_design.md")


def features(m):
    a = m["arc"].astype(float)
    n = len(a)
    fields = np.zeros((n, 7, 13))
    fields[m["live"]] = m["window"]
    parts = [a, fields.reshape(n, -1)]
    src, dst = m["src"], m["dst"]
    w = m["edge"][:, 7]
    for i, j in ((src, dst), (dst, src)):
        den = np.bincount(i, weights=w, minlength=n)
        h = np.zeros_like(a)
        np.add.at(h, i, a[j] * w[:, None])
        parts.extend([h / np.maximum(den[:, None], 1e-9), np.c_[den, np.bincount(i, minlength=n)]])
    v = np.column_stack(parts)
    return (np.sign(v) * np.log1p(abs(v))).astype("f")


def build(p):
    jobs = read(OUT / "verified.json")
    if jobs["errors"] or len(jobs["good"]) != 228 or jobs["lock"] != sha(OUT / "lock.json"):
        raise ValueError("Unverified labels")
    maps = {}
    for i in np.flatnonzero(p.real):
        r = p.rows[i]
        y = []
        for h in r["bank_ids"][1][2:]:
            path = OUT / "traces" / (h + ".npz")
            info = jobs["good"][h]
            if info["job"]["key"] != r["key"] or sha(path) != info["sha"]:
                raise ValueError("Label join")
            with np.load(path) as z:
                y.append(z["road"][[30, 50, 60]].T)
        with np.load(p.paths[i]) as z:
            x = dict(z)
        flow = x["arc"][:, 22]
        target = np.mean(y, axis=0).astype("f")
        if target.shape != (len(flow), 3):
            raise ValueError("Road alignment")
        maps[i] = (features(x), flow, target)
    if sum(a[2].sum() for a in maps.values()) * 4 != 56397:
        raise ValueError("Mass")
    return maps


def counts(m, y):
    return m - y + y * (y.clamp_min(1e-12).log() - m.log())


class Network(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(n, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.constant_(self.local[-1].bias, -5.0)
        self.head = nn.Sequential(
            nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 5)
        )

    def forward(self, b):
        mass = (b["flow"][:, None] + 0.05) * self.local(b["x"]).sigmoid() + 1e-7
        total = mass.new_zeros((len(b["context"]), 3)).index_add_(0, b["owner"], mass)
        h = self.head(torch.cat((total.log1p() / 6, b["context"]), 1))
        return mass, total, h[:, :4], h[:, 4].sigmoid()


def loss(out, b, arm):
    m, M, pred, h = out
    spatial = counts(m, b["road"]).mean(1)
    whole = counts(M, b["total"]).mean(1)
    count = (spatial @ b["road_weight"] if arm == "J" else whole @ b["weight"]) / 2000
    regression = ((pred - b["target"]).square().sum(1)) @ b["weight"]
    risk = (h - b["risk"]).square() @ b["weight"]
    return regression + 0.04 * risk + 0.1 * count


def batches(p, maps, f, device):
    fit, stop, test = [ids[p.real[ids]] for ids in p.split(f)]
    x = np.concatenate([maps[i][0] for i in fit]).astype(float)
    mean = x.mean(0)
    sd = x.std(0).clip(min=1e-4)

    def get(ids):
        feat, flow, road = [np.concatenate(val) for val in zip(*(maps[i] for i in ids))]
        owner = np.repeat(np.arange(len(ids)), [len(maps[i][0]) for i in ids])
        weights = p.weights(ids)
        total = np.array([maps[i][2].sum(0) for i in ids])
        ctx = np.c_[
            p.b["B"][ids],
            [p.rows[i]["width"] / 5 for i in ids],
            [np.log1p(maps[i][1].sum()) / 12 for i in ids],
        ]
        obj = dict(
            x=np.clip((feat - mean) / sd, -8, 8),
            flow=flow,
            road=road,
            context=ctx,
            total=total,
            target=encode(p.y[ids], p.b["B"][ids]),
            risk=p.risk[ids, 1],
            weight=weights,
            road_weight=weights[owner],
        )
        batch = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in obj.items()}
        batch["owner"] = torch.as_tensor(owner, dtype=torch.long, device=device)
        return ids, batch

    return [get(idx) for idx in (fit, stop, test)], mean, sd


def train(p, parts, signature, f, seed, arm, device):
    (_, b), (stop, v), (test, t) = parts
    task = f"{arm}-{f}-{seed}"
    folder = DEST / task
    folder.mkdir(exist_ok=True)
    sig = [signature, task, str(torch.__version__)]
    if (folder / "history.json").exists():
        h = read(folder / "history.json")
        if h["signature"] != sig or sha(folder / "out.npz") != h["predictions"]:
            raise ValueError("Previous run")
        return
    torch.manual_seed(seed)
    model = Network(b["x"].shape[1]).to(device)
    init = hashlib.sha256(
        b"".join(x.detach().cpu().numpy().tobytes() for x in model.parameters())
    ).hexdigest()
    opt = torch.optim.AdamW(
        [
            dict(
                params=[x for x in model.parameters() if x.ndim == n],
                weight_decay=0.01 if n == 2 else 0.0,
            )
            for n in (1, 2)
        ],
        lr=0.003,
    )
    st = restore(folder, model, opt, sig)
    if st.setdefault("init", init) != init:
        raise ValueError("Initial weights")
    while not st["done"]:
        step = st["step"] + 1
        lr = (
            0.003 * step / 10
            if step <= 10
            else 0.0001 + 0.00145 * (1 + math.cos(math.pi * (step - 10) / 290))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        val = loss(model(b), b, arm)
        val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        st.update(step=step, epoch=step)
        if step % 10 == 0:
            model.eval()
            with torch.no_grad():
                raw = model(v)[2].cpu().numpy()
            score = p.score(stop, decode(raw, p.b["B"][stop], p.profile[stop]))
            st["curve"].append([step, score])
            st["passes"].append([step, float(val.detach()), lr])
            if st["score"] is None or score < st["score"]:
                st.update(
                    best=step,
                    score=score,
                    best_weights={
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    },
                )
            if step >= 100 and st["score"] > 0.995 * min(
                z for k, z in st["curve"] if k <= step - 50
            ):
                st["done"] = "plateau"
            elif step == 300:
                st["done"] = "cap"
            checkpoint(folder, model, opt, st)
            if (DEST / "PAUSE").exists() or time.time() >= 1797670800:
                raise SystemExit("Budget pause")
    model.load_state_dict(st["best_weights"])
    model.eval()
    with torch.no_grad():
        mass, total, raw, h = [z.cpu().numpy() for z in model(t)]
    if not all(np.isfinite(z).all() for z in (mass, total, raw, h)):
        raise ValueError("Predictions")
    dest = folder / "out.npz"
    np.savez_compressed(dest, mass=mass, total=total, raw=raw, risk=h, ids=test)
    st["predictions"] = sha(dest)
    tmp = folder / "history.tmp"
    tmp.write_text(
        json.dumps({k: v for k, v in st.items() if k != "best_weights"}, allow_nan=False)
    )
    tmp.replace(folder / "history.json")
    print(
        task,
        st["best"],
        st["step"],
        round(st["score"], 4),
        torch.cuda.max_memory_allocated(),
        flush=True,
    )


def run_all():
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = Panel()
    maps = build(p)
    DEST.mkdir(exist_ok=True)
    hashes = {
        str(a): sha(a)
        for a in [Path(__file__), DESIGN, OUT / "verified.json", p.root / "index.json"]
    }
    lock = DEST / "lock.json"
    if lock.exists() and read(lock) != hashes:
        raise ValueError("Run drift")
    lock.write_text(json.dumps(hashes, sort_keys=True))
    for f in (1, 2, 3):
        parts, mean, sd = batches(p, maps, f, "cuda")
        np.savez(DEST / f"stats{f}.npz", mean=mean, sd=sd)
        for s in SEEDS:
            for k in ("J0", "J"):
                train(p, parts, sha(lock), f, s, k, "cuda")


if __name__ == "__main__":
    run_all()
