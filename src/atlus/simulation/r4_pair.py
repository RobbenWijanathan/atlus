"""Paired intervention on a fixed canvas. Regenerate policy assignments after the edit."""

from dataclasses import replace
import json
import numpy as np
from .r4_layouts import Design, generate, Frame, compile_graph
from .r4_profile import ROOT, REPORT, run_profile, Domain, dump, table, profile
from .r4_verify import replay
from .plan_inbound_v2 import read


def compare(before, after, seeds):
    def index(cases):
        return {(r["seed"], r["policy"], r["workload"], r["density"]): r for r in cases}

    p, q = index(before), index(after)
    if p.keys() != q.keys() or not p:
        raise ValueError("Unpaired cells")
    for k, r in p.items():
        if any(
            r[f] != q[k][f]
            for f in ("domain", "protocol", "driver", "offered", "radius", "absolute", "horizon")
        ):
            raise ValueError("Different treatment exposures")
    a, b = profile(before, seeds), profile(after, seeds)
    deltas = np.subtract(b["bank_estimates"], a["bank_estimates"])
    result = dict(
        parent=a,
        child=b,
        delta=b["estimate"] - a["estimate"],
        bank_deltas=deltas.tolist(),
        policy_deltas={k: b["by_policy"][k] - v for k, v in a["by_policy"].items()},
        deadline_deltas={k: b["sensitivity"][k] - v for k, v in a["sensitivity"].items()},
        decision="unresolved",
    )
    if len(deltas) == len(seeds) >= 8 and all(r["offered"] for r in before):
        # Resample whole paired banks, preserving policy and workload dependence.
        # For unequal exposure use the full exposure-weighted functional.
        from .r4_score import DENSITIES, BANDS, POLICIES
        from itertools import product

        keys = list(product(DENSITIES, BANDS, POLICIES))
        counts = np.array([[p[s, c, w, d]["offered"] for d, w, c in keys] for s in seeds])
        gains = np.array(
            [
                [
                    q[s, c, w, d]["utilities"]["4"] - p[s, c, w, d]["utilities"]["4"]
                    for d, w, c in keys
                ]
                for s in seeds
            ]
        )
        mult = np.random.default_rng(44003).multinomial(
            len(seeds), np.full(len(seeds), 1 / len(seeds)), 5000
        )
        means = (
            ((mult @ gains) / (mult @ counts)).reshape(-1, 4, len(BANDS) * len(POLICIES)).mean(2)
        )
        result["exploratory_interval"] = np.percentile(
            means @ np.array([1, 2, 2, 1]) / 6, [2.5, 97.5]
        ).tolist()
    return result


def main():
    design = Design("grid", 5, 2.5)
    original = generate(design)
    kept = tuple(l for l in original.links if {l.u, l.v} != {"12", "17"})
    if len(kept) != len(original.links) - 2:
        raise ValueError("Expected one two-way road")
    g = compile_graph(replace(original, links=kept), Frame(half_m=1250))
    seeds = (45001, 45002)
    _, after = run_profile(g, Domain.square(2.5), seeds, ROOT)
    rows = read(REPORT / "r4_profile.csv")
    import zipfile

    before = []
    for row, edited in zip(rows, after, strict=True):
        with zipfile.ZipFile(ROOT / (row["key"] + ".zip")) as z:
            before.append(json.loads(z.read("result.json")))
        old = replay(ROOT, row)[0]
        new = replay(ROOT, dict(key=edited["key"], points=edited["points"]))[0]
        np.testing.assert_array_equal(old, new)
    result = compare(before, after, seeds)
    dump(REPORT / "r4_edit.json", result)
    table(REPORT / "r4_edit.csv", [{k: r[k] for k in rows[0]} for r in after])
    print(result["delta"], result["bank_deltas"])


if __name__ == "__main__":
    main()
