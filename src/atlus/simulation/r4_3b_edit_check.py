"""Exploratory diagnosis of the matched removal reversal, including incomplete trips."""

import csv
import io
import json
import zipfile

import numpy as np
import shapely as sh

from .r4_3b import SEEDS, GRID, ROOT, REPORT, graph, design, table, sha
from .plan_inbound_v2 import read


def values(row, labels):
    path = ROOT / (row["key"] + ".zip")
    if sha(path) != labels[row["key"]]["archive_sha"]:
        raise ValueError("Changed archive")
    with zipfile.ZipFile(path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
    if any(r["status"] not in ("arrived", "unfinished", "not_inserted") for r in rows):
        raise ValueError("Need complete snapping and routing for subgroup attribution")

    def col(k):
        return np.array([float(r[k]) for r in rows])

    requests = np.column_stack(
        [col(k) for k in ("id", "scheduled", "x0", "y0", "x1", "y1", "speed_factor")]
    )
    roads = np.array([sh.LineString(r.points) for r in graph(row["name"]).roads])
    endpoints = np.column_stack(
        [
            sh.get_coordinates(
                sh.line_interpolate_point(roads[col(k).astype(int)], col("offset_" + k))
            )
            for k in ("start", "end")
        ]
    )
    return (
        requests,
        endpoints,
        np.column_stack([col("u3"), col("u4"), col("u5"), (col("arrival") >= 0) * 1.0]),
    )


def main():
    manifest = json.loads((REPORT / "r4_3b_manifest.json").read_bytes())
    for k, v in manifest["files"].items():
        if sha(REPORT / k) != v:
            raise ValueError("Changed source")
    labels = {r["key"]: r for r in read(REPORT / "r4_3b_labels.csv")}
    main_effect = {
        int(r["offered"]): r for r in read(REPORT / "r4_3b_edits.csv") if r["name"] == "removal"
    }
    rows = {
        (r["name"], r["seed"], r["offered"]): r
        for r in design()
        if r["workload"] == "inbound" and r["rule"] in ("spaced", "keep_flat")
    }
    result = []
    for seed in SEEDS:
        for n in GRID:
            a, x, base = values(rows["base", seed, n], labels)
            b, y, edit = values(rows["removal", seed, n], labels)
            np.testing.assert_array_equal(a, b)
            moved = np.max(abs(x - y), axis=1) > 1e-6
            effect = edit - base
            np.testing.assert_allclose(
                effect[:, 1].mean(), float(main_effect[n][str(seed)]), atol=1e-10
            )
            for subset, mask in [
                ("all", np.ones(n, bool)),
                ("same", ~moved),
                ("moved", moved),
                ("prefix", np.arange(n) < 125),
            ]:
                if not mask.any():
                    raise ValueError("No subgroup observations")
                strict, primary, lenient, finish = effect[mask].mean(axis=0)
                result.append(
                    dict(
                        seed=seed,
                        offered=n,
                        subset=subset,
                        count=int(mask.sum()),
                        strict=strict,
                        delta=primary,
                        lenient=lenient,
                        completion_pp=finish * 100,
                        contribution=primary * mask.mean(),
                    )
                )
    table(REPORT / "r4_3b_edit_check.csv", result)


if __name__ == "__main__":
    main()
