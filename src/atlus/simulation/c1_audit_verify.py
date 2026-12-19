"""Verify local and remote fits against original fold identities and CPU outputs."""

import argparse
import numpy as np
import torch
from .p7_data import decode
from .p7_train import Model, predict
from .c1_audit_train import Network, pack, primary, maps, offsets
from .c1_audit import Panel, OUT, FOLDS, read, store, save, sha, Path


def verify_legacy(p, f):
    spec = read(OUT / "legacy.json")
    base = Path("dataset/outputs/colab-v2") / spec["campaign"]
    assert sha(base / "staging.json") == spec["staging"]
    for rel, h in read(base / "staging.json")["files"].items():
        assert sha(base / rel) == h
    fit, _, ids = p.split(f)
    folder = base / "returned" / f"BG{f}-71"
    h = read(folder / "history.json")
    assert h["done"] and h["signature"][:2] == [p.signature, folder.name]
    assert h["predictions"] == sha(folder / "predictions.npz")
    data = sorted(folder.glob("*.pt"))[-1]
    assert sha(data) == data.stem.split("-")[-1]
    state = torch.load(data, map_location="cpu", weights_only=True)["state"]
    assert state["signature"] == h["signature"] and state["best"] == h["best"] and state["done"]
    assert state["step"] == ((len(fit) + 15) // 16) * h["epoch"]
    model = Model("G", "B", p.x["B"][fit])
    model.load_state_dict(state["best_weights"])
    graphs = {}
    for i in ids:
        with np.load(p.paths[i]) as z:
            graphs[i] = {k: z[k] for k in ("arc", "edge", "src", "dst", "length", "road", "region")}
    raw = predict(model, torch.tensor(p.x["B"], dtype=torch.float32), graphs, ids, "cpu")["raw"]
    with np.load(folder / "predictions.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_allclose(raw, z["raw"], atol=2e-4, rtol=2e-4)
        y = decode(z["raw"], p.b["B"][ids], p.profile[ids])
    error = float(100 * abs(y - decode(raw, p.b["B"][ids], p.profile[ids])).max())
    store(
        p,
        "legacy",
        f,
        ids,
        y,
        best=h["best"],
        epoch=h["epoch"],
        replay_max=error,
        weights=sha(data),
    )
    return error


@torch.no_grad()
def verify_current(p, graphs, f, name):
    ids = p.split(f)[2]
    path = OUT / f"{name}-{f}.pt"
    receipt = read(path.with_suffix(".json"))
    assert receipt["weights"] == sha(path) and receipt["panel"] == p.signature
    np.testing.assert_array_equal(receipt["ids"], ids)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["signature"] == [
        p.signature,
        sha(OUT / "maps.json"),
        sha(Path(__file__).with_name("c1_audit_train.py")),
        sha(Path(__file__).with_name("c1_net.py")),
        name,
        f,
    ]
    assert state["curve"] == [
        tuple(v) if isinstance(state["curve"][0], tuple) else v for v in receipt["curve"]
    ]
    assert state["done"] and all(torch.isfinite(t).all() for t in state["model"].values())
    model = Network("G").eval()
    model.load_state_dict(state["best"])
    values = []
    for start in range(0, len(ids), 8):
        ii = ids[start : start + 8]
        m = pack([graphs[i] for i in ii], "G", "cpu")
        area = np.array([p.rows[i]["width"] ** 2 for i in ii]).repeat(2)
        load = np.tile([125, 2000], len(ii))
        ctx = torch.tensor(
            np.c_[area, load, load / area, np.ones(len(area)), np.zeros((len(area), 3))],
            dtype=torch.float32,
        )
        owner = torch.arange(len(ii)).repeat_interleave(2)
        if name == "anchored":
            bias = offsets(torch.tensor(p.b["B"][ii], dtype=torch.float32)).repeat_interleave(2, 0)
            hook = model.head.register_forward_hook(lambda module, args, v: v + bias)
        values.append(model(m, ctx, owner).reshape(-1, 2, 2).numpy())
        if name == "anchored":
            hook.remove()
    y = np.concatenate(values)
    np.testing.assert_allclose(y, receipt["prediction"], rtol=2e-4, atol=2e-4)
    return float(100 * abs(y - receipt["prediction"]).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["legacy", "local"])
    parser.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    p = primary(Panel())
    if args.mode == "local":
        graphs = maps(p)
    for f in args.folds:
        result = {}
        if args.mode == "local":
            for name in ("direct", "anchored"):
                result[name] = verify_current(p, graphs, f, name)
        else:
            result["legacy"] = verify_legacy(p, f)
        save(OUT / f"verified-{args.mode}-{f}.json", result)
        print(f, result, flush=True)
