"""Compile the unchanged C1 encoder inputs from the archived historical drawings."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .c1_sources import save
from .c1_adapter import features
from .p7_build import graph
from .p7_data import ROOT, sha
from .r4_demand import Domain
from .c1_audit import OUT, read


def build(item):
    index, row, digest = item
    dest = OUT / "maps" / (str(index) + ".npz")
    source = ROOT / "panel/maps" / (row["key"] + ".npz")
    if sha(source) != digest:
        raise ValueError("Historical map changed")
    g, c = graph(row)
    # The historical synthetic bundle serializes immutable tuples as JSON lists.
    from dataclasses import replace

    arrays = lambda seq: tuple(map(tuple, seq))
    g = replace(
        g,
        frame=replace(g.frame, center=tuple(g.frame.center)),
        nodes=arrays(g.nodes),
        incoming=arrays(g.incoming),
        outgoing=arrays(g.outgoing),
        movements=arrays(g.movements),
        roads=tuple(replace(r, points=arrays(r.points), arcs=tuple(r.arcs)) for r in g.roads),
    )
    x = features(g, Domain.square(float(row["width"])))
    with np.load(source) as z:
        a = z["arc"]
        np.testing.assert_allclose(a[:, 0], np.expm1(x["road"][:, 0]), rtol=2e-6)
        np.testing.assert_array_equal(a[:, 1], x["road"][:, 4])
        np.testing.assert_array_equal(a[:, 3], c["priorities"])
        # Hold infrastructure fixed at the historical policy. No raster arm here.
        x["priority_changes"] = np.array(np.count_nonzero((a[:, 3] == 2) != x["road"][:, 5]))
        x["road"][:, 5] = a[:, 3] == 2
        del x["pixel"], x["image"]
        np.testing.assert_array_equal(
            np.asarray(g.movements), np.column_stack([z["src"], z["dst"]])
        )
        np.testing.assert_allclose(a[:, 11:15], np.expm1(x["road"][:, 10:]), atol=2e-5)
    np.savez(dest, **x)
    return index, sha(dest)


if __name__ == "__main__":
    (OUT / "maps").mkdir(exist_ok=True, parents=True)
    p = ROOT / "panel/index.json"
    doc = read(p)
    todo = [(i, r, doc["files"][r["key"]]) for i, r in enumerate(doc["rows"]) if r["profile"]]
    with ProcessPoolExecutor(2) as pool:
        files = {}
        for i, h in pool.map(build, todo, chunksize=3):
            files[str(i)] = h
            if len(files) % 50 == 0:
                print(len(files), flush=True)
        assert len(files) == 519
        save(OUT / "maps.json", dict(files=files, panel=sha(p)))
        print("Verified", len(files))
