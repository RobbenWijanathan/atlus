"""Numerical and recovery gates on fitting examples only."""

import tempfile
from pathlib import Path
import numpy as np
import torch
from . import p7_train as tr
from .p7_data import Panel, encode, decode, schedule


def check(p, maps, device="cpu"):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tasks = schedule()
    assert len(set(tasks)) == len(tasks) == 9
    for f in [1, 2, 3, 0]:
        ids, stop, _ = p.split(f)
        for w in (p.weights(ids, True), p.risk_weights(ids)):
            np.testing.assert_allclose([w.sum(), w[p.real[ids]].sum()], [1, 0.5])
        assert not p.risk_weights(ids)[~p.profile[ids]].any()
        if f:
            assert p.score(stop, p.y[stop]) == 0
    y = encode(p.y, p.b["B"])
    np.testing.assert_allclose(decode(y, p.b["B"], p.profile), p.y, atol=1e-7)
    ids = p.split(1)[0]
    ex = np.r_[
        ids[p.real[ids]][:1], ids[~p.profile[ids]][:1], ids[p.profile[ids] & ~p.real[ids]][:3]
    ]

    def t(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    x = t(p.x["B"][ex])
    w, v = [
        t(a[np.searchsorted(ids, ex)] * len(ids))
        for a in (p.weights(ids, True), p.risk_weights(ids))
    ]
    for kind in "GLQ":
        torch.manual_seed(71)
        model = tr.Model(kind, "B", p.x["B"][ids]).to(device).eval()
        # cuDNN needs training-mode reserve space for the backward pass.
        # The single-layer GRU has zero dropout. Other dropout stays disabled here.
        if kind != "G":
            model.pressure.gru.train()
        opt = tr.optimizer(model)

        def step(size):
            model.zero_grad()
            outputs = []
            for j in range(0, len(ex), size):
                sl = slice(j, j + size)
                idx = ex[sl]
                pred, _, seq = model(
                    x[sl], tr.pack([maps[i] for i in idx], kind, device), return_map=True
                )
                outputs.append(pred.detach())
                parts = tr.components(pred, t(y[idx]), t(p.risk[idx]), w[sl], v[sl])
                aux = ((seq - t(p.time[idx])).square().mean((1, 2)) * v[sl]).sum()
                ((parts @ t([1, 0.04]) + 0.04 * aux) / len(ex)).backward()
            grads = torch.cat([a.grad.flatten() for a in model.parameters() if a.grad is not None])
            assert torch.isfinite(grads).all()
            return torch.cat(outputs), grads

        a, b = step(5)
        c, d = step(4)
        torch.testing.assert_close(a, c, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(b, d, atol=2e-4, rtol=2e-4)
        if kind in "GLQ":
            m = maps[ex[0]].copy()
            for k in ("edge", "src", "dst"):
                m[k] = m[k][::-1].copy()
            if "move" in m:
                m["move"] = len(m["edge"]) - 1 - m["move"]
            torch.testing.assert_close(
                model(x[:1], tr.pack([m], kind, device)), a[:1], atol=2e-5, rtol=2e-5
            )
        if kind == "L":
            local = {k: v.detach().clone() for k, v in model.state_dict().items()}
            prev = a
        if kind == "Q":
            for k, val in model.state_dict().items():
                torch.testing.assert_close(val, local[k], atol=0, rtol=0)
            assert not torch.equal(a, prev)
        opt.step()
        model.train()
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            path = tr.checkpoint(folder, model, opt, dict(signature="test", step=1))
            (folder / ("00000002-" + 64 * "0" + ".pt")).write_bytes(path.read_bytes()[:100])
            old = step(4)[0]
            opt.step()
            saved = [a.detach().clone() for a in model.parameters()]
            tr.restore(folder, model, opt, "test")
            new = step(4)[0]
            opt.step()
            torch.testing.assert_close(old, new, atol=1e-5, rtol=1e-5)
            for before, (name, after) in zip(saved, model.named_parameters()):
                torch.testing.assert_close(
                    before, after, atol=2e-5, rtol=2e-5, msg=lambda msg: name + " " + msg
                )
        print(kind, "passed", flush=True)


if __name__ == "__main__":
    p = Panel()
    check(p, tr.cache(p), "cuda" if torch.cuda.is_available() else "cpu")
