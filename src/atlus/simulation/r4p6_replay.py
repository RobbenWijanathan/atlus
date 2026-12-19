"""Recompile primary inputs from original drawings without simulation."""

import zipfile
import numpy as np
from .r4p6_data import Panel
from .r4p5_build import f, read_graph
from .r4p5_banks import inventory, d
from .phase6_score import compile_map


def run():
    p = Panel()
    samples = {}
    for i, r in enumerate(p.rows):
        if not r["profile"]:
            continue
        with np.load(p.paths[i]) as a:
            n = len(a["arc"])
        k = ("real" if r["real"] else r["family"], r["width"])
        samples[k] = max(samples.get(k, (0, 0)), (n, i))
    cities = {m["city"]: m for m in inventory() if m["role"] == "development"}
    with zipfile.ZipFile(f.BUNDLE) as z:
        meta = {x["key"]: x for x in f.rows(z, "inputs")}
        for (family, w), (n, i) in sorted(samples.items()):
            r = p.rows[i]
            if r["real"]:
                g, _ = d.connected(list(d.roads(cities[r["group"]])), float(w))
                c = d.settings(next(d.scenarios(g)).policy)
            else:
                g, c = read_graph(z, meta[r["key"]])
            data = compile_map(g, c, float(w))
            with np.load(p.paths[i]) as cached:
                for key, x in data.items():
                    np.testing.assert_allclose(x, cached[key], atol=2e-5, rtol=2e-6, err_msg=key)
            print(family, w, n, flush=True)


if __name__ == "__main__":
    run()
