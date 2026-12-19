"""Paired development-only embedding interventions with unchanged context."""

from collections import defaultdict
import json
import numpy as np
import torch
from .phase6_evaluate import read, bootstrap, interval
from .phase6_score import GPU, load
from .r4p6_data import Panel, ROOT, decode


def audit(p, k):
    output = defaultdict(lambda: defaultdict(list))
    covered = defaultdict(set)
    for f in (1, 2, 3):
        z = read(p, k, f)
        model, sig = load(GPU / f"B{k}{f}-71", "B" + k)
        if sig != p.signature:
            raise ValueError("Mismatch")
        ids = z["ids"]
        original = np.c_[z["raw"], z["risk"]]
        buckets = defaultdict(lambda: defaultdict(list))
        for j, i in enumerate(ids):
            r = p.rows[i]
            if r["profile"]:
                buckets[r["real"], r["width"], r["work"], r["rule"]][r["group"]].append(j)

        def compare(tag, idx, other):
            base = original[idx]
            ii = ids[idx]

            def project(a):
                return 100 * decode(a[:, :4], p.b["B"][ii], p.profile[ii])[:, :, 0]

            a, b = project(base), project(other)
            y = 100 * p.y[ii, :, 0]

            def risk(a):
                return (a[:, 4:].clip(0, 1) - p.risk[ii]) ** 2

            impact = np.c_[
                abs(b - a).mean(1), (abs(b - y) - abs(a - y)).mean(1), risk(other) - risk(base)
            ]
            for i, v in zip(ii, impact):
                name = ("real" if p.real[i] else "synthetic") + "_" + tag
                output[name][p.group[i]].append(v)
                covered[name].add(i)

        idx = np.flatnonzero(p.profile[ids])
        compare("zero", idx, z["bypass"][idx])
        for rep in range(20):
            rng = np.random.default_rng(61011 + rep)
            pairs = []
            for bucket in buckets.values():
                if len(bucket) < 2:
                    continue
                chosen = rng.permutation([v[rep % len(v)] for v in bucket.values()])
                pairs.extend(zip(chosen, np.roll(chosen, 1)))
            if pairs:
                a, b = np.array(pairs).T
                assert np.all(p.group[ids[a]] != p.group[ids[b]])
                with torch.no_grad():
                    swapped = model(
                        torch.tensor(p.x["B"][ids[a]]), spatial=torch.tensor(z["spatial"][b])
                    ).mean(1)
                compare("swap", a, swapped.numpy())
    results = {}
    for key, by in output.items():
        draws = bootstrap(p, by)
        values = np.array([np.mean(by[g], 0) for g in sorted(by)])
        results[key] = dict(
            groups=len(by),
            profiles=len(covered[key]),
            effects={
                name: interval(vals, draws)
                for name, vals in zip(
                    ["movement", "error_change", "drop_brier_change", "stall_brier_change"],
                    values.T,
                )
            },
        )
    return results


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = Panel()
    (ROOT / "spatial.json").write_text(
        json.dumps({k: audit(p, k) for k in "CG"}, allow_nan=False, indent=2)
    )
