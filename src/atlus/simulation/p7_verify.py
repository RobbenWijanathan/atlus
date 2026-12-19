"""Independent CPU replay of assessment outputs and assignment sensitivity."""

from pathlib import Path
import json
import time
import numpy as np
import torch
from .p7_data import ROOT, Panel, sha, decode
from .p7_evaluate import folder, read
from .p7_models import Model, pack
from .p7_train import predict, cache
from .p7_build import static, graph
from .p7_features import compile_windows


def load_fit(path):
    hist = read(path / "history.json")
    for file in sorted(path.glob("*.pt"), reverse=True):
        if sha(file) != file.stem.split("-")[-1]:
            continue
        state = torch.load(file, map_location="cpu", weights_only=True)["state"]
        if (
            state["signature"] == hist["signature"]
            and state["done"]
            and state["best"] == hist["best"]
        ):
            model = Model(path.name[1], "B", np.zeros((2, 280), dtype="f"))
            model.load_state_dict(state["best_weights"])
            return model.eval(), file
    raise IOError("Missing final " + path.name)


def halves():
    p = Panel()
    dest = ROOT / "half"
    dest.mkdir(exist_ok=True)
    files = {}
    for i in np.flatnonzero(p.real):
        r = p.rows[i]
        data = static(r)
        g, _ = graph(r)
        for side in range(2):
            z = compile_windows(g, data, r["width"], side)
            path = dest / (r["key"] + "-" + str(side) + ".npz")
            np.savez_compressed(path, **z)
            files[path.name] = sha(path)
    (dest / "index.json").write_text(json.dumps(files, sort_keys=True))
    print("half maps", len(files))


def verify():
    torch.set_num_threads(3)
    p = Panel()
    maps = cache(p)
    x = torch.as_tensor(p.x["B"], dtype=torch.float32)
    dest = ROOT / "half"
    files = read(dest / "index.json")
    reports = {}
    scores = []
    for f in (1, 2, 3):
        ids = p.split(f)[2]
        for k in "GLQ":
            path = folder(k, f)
            if not (path / "history.json").exists():
                continue
            model, file = load_fit(path)
            h = read(path / "history.json")
            if h["signature"][0] != p.signature or h["predictions"] != sha(
                path / "predictions.npz"
            ):
                raise ValueError("Run signature")
            start = time.perf_counter()
            new = predict(model, x, maps, ids, "cpu")
            elapsed = time.perf_counter() - start
            delta = {}
            with np.load(path / "predictions.npz") as old:
                for key in ("raw", "risk", "time"):
                    diff = abs(old[key] - new[key])
                    delta[key] = float(diff.max())
                    np.testing.assert_allclose(old[key], new[key], atol=1e-5, rtol=1e-4)
            reports[path.name] = dict(file=file.name, errors=delta, n=len(ids), cpu_s=elapsed)
            print(path.name, len(ids), delta, flush=True)
            if k == "Q":
                real = ids[p.real[ids]]
                outputs = []
                for side in range(2):
                    selected = maps.copy()
                    for i in real:
                        name = p.rows[i]["key"] + "-" + str(side) + ".npz"
                        if sha(dest / name) != files[name]:
                            raise ValueError(name)
                        with np.load(dest / name) as z:
                            selected[i] = dict(maps[i], **dict(z))
                    halves_out = predict(model, x, selected, real, "cpu")
                    y = decode(halves_out["raw"], p.b["B"][real], p.profile[real]) * 100
                    outputs.append(np.c_[y[:, :, 0], halves_out["risk"].clip(0, 1)])
                for i, a, b in zip(real, *outputs, strict=True):
                    scores.append(
                        dict(
                            group=p.group[i],
                            key=p.rows[i]["key"],
                            first=a.tolist(),
                            second=b.tolist(),
                        )
                    )
    if len(scores) == 57:
        a = np.array([np.abs(np.subtract(s["first"], s["second"])) for s in scores])
        reports["half_difference"] = dict(
            columns=["low", "high", "E", "H"],
            mean=np.mean(
                [a[[s["group"] == g for s in scores]].mean(0) for g in set(p.group[p.real])], 0
            ).tolist(),
            maximum=a.max(0).tolist(),
        )
    reports["halves"] = scores
    (ROOT / "cpu_check.json").write_text(json.dumps(reports, allow_nan=False, indent=2))


if __name__ == "__main__":
    import sys

    if "--prepare" in sys.argv:
        halves()
    else:
        verify()
