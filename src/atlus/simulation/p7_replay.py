"""Drawing-only replay and feature parity checks on the largest primary profiles."""

import time
import numpy as np
from .p7_features import compile_windows
from .p7_build import graph
from .p7_data import Panel
from .r4p5_features import features
from .r4b_features import compile_inputs
from .r4p6_data import attach


def compile_map(g, c, km, half=None):
    a = features(g, c, km)
    roads = np.array([arc.road for arc in g.arcs])
    a["return_kind"] = np.where(roads[a["src"]] == roads[a["dst"]], 2, a["edge"][:, 2])
    _, raw = next(compile_inputs(g, c, km, "inbound", 500, [dict(key="ref", offered=2000)]))
    if raw["common"][2] <= 0 or len(g.arcs) > 7592:
        raise ValueError("Unsupported drawing")
    out = attach(a, raw)
    for k in ("image", "pixel"):
        del out[k]
    out.update(compile_windows(g, raw, km, half))
    return out


if __name__ == "__main__":
    p = Panel()
    for real in (False, True):
        ids = np.flatnonzero(p.profile & (p.real == real))
        counts = []
        for i in ids:
            with np.load(p.paths[i]) as z:
                counts.append(len(z["arc"]))
        i = ids[np.argmax(counts)]
        r = p.rows[i]
        g, c = graph(r)
        start = time.perf_counter()
        out = compile_map(g, c, float(r["width"]))
        elapsed = time.perf_counter() - start
        np.testing.assert_allclose(out.pop("pooled"), r["pooled"], atol=1e-5, rtol=1e-4)
        assert int(out.pop("overflow")) == r["overflow"]
        with np.load(p.paths[i]) as z:
            assert set(out) == set(z.files)
            for k, v in out.items():
                np.testing.assert_allclose(z[k], v, atol=1e-5, rtol=1e-4, err_msg=k)
        print("replay", real, max(counts), round(elapsed, 2), flush=True)
