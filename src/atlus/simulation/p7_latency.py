"""Development timing. Measure compiling a prepared metric graph and cached CPU prediction separately."""

import json
import time
from collections import defaultdict
import numpy as np
import torch
from .p7_data import ROOT, Panel, decode
from .p7_verify import load_fit
from .p7_evaluate import folder
from .p7_models import pack
from .p7_replay import graph, compile_map


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    p = Panel()
    ids = p.split(2)[2]
    model, _ = load_fit(folder("Q", 2))
    selected = defaultdict(list)
    for i in ids[p.profile[ids]]:
        r = p.rows[i]
        with np.load(p.paths[i]) as z:
            selected[(r["real"], r["width"])].append((len(z["arc"]), int(i)))
    times = []
    with np.load(folder("Q", 2) / "predictions.npz") as z:
        refs = decode(z["raw"], p.b["B"][ids], p.profile[ids])
    for (real, width), indices in sorted(selected.items()):
        for rank in np.unique(np.linspace(0, len(indices) - 1, 4, dtype=int)):
            n, i = sorted(indices)[rank]
            r = p.rows[i]
            g, c = graph(r)
            start = time.perf_counter()
            data = compile_map(g, c, width)
            built = time.perf_counter()

            def score():
                x = data["common"][None]
                out = model(torch.as_tensor(x), pack([data], "Q", "cpu")).mean(1).numpy()
                return decode(out[:, :4], x[:, [0, 2]], np.ones(1))[0]

            prediction = score()
            first = time.perf_counter()
            np.testing.assert_allclose(
                prediction, refs[np.flatnonzero(ids == i)[0]], atol=1e-5, rtol=1e-4
            )
            cached = []
            for _ in range(5):
                a = time.perf_counter()
                np.testing.assert_allclose(score(), prediction, atol=1e-5, rtol=1e-4)
                cached.append(time.perf_counter() - a)
            times.append(
                dict(
                    key=r["key"],
                    real=real,
                    width=width,
                    roads=n,
                    compile=built - start,
                    cold_graph_to_score=first - start,
                    cached=float(np.median(cached)),
                )
            )
    out = dict(rows=times, n=len(times), device="CPU two threads", fold=2, model="Q")
    for key in ("compile", "cold_graph_to_score", "cached"):
        out[key] = np.percentile([r[key] for r in times], [50, 90]).tolist()
    (ROOT / "latency.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    run()
