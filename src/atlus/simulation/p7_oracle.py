"""Distinguish knowing a bank's queue from predicting a drawing's expected queue."""

import json
from itertools import combinations
import numpy as np
from .p7_road import DEST, OUT, SEEDS, Panel, read, sha
from .p7_geometry import regress
from .p7_evaluate import draws, old


def run():
    p = Panel()
    maps = np.flatnonzero(p.real)
    ledger = read(OUT / "verified.json")["good"]
    series = np.zeros((p.n, 4, 3))
    score = np.zeros((p.n, 4))
    context = np.zeros((p.n, 4))
    for i in maps:
        r = p.rows[i]
        score[i] = 100 * np.array(r["repeat_y"])[2:, 1, 0]
        for j, h in enumerate(r["bank_ids"][1][2:]):
            path = OUT / "traces" / (h + ".npz")
            if sha(path) != ledger[h]["sha"]:
                raise ValueError(h)
            with np.load(path) as z:
                series[i, j] = z["road"][[30, 50, 60]].sum(1)
        with np.load(p.paths[i]) as z:
            context[i] = [*p.b["B"][i], r["width"], np.log1p(z["route"].sum())]
    names = sorted(set(p.group[maps]))
    boot = draws(p, names)
    result = {}
    for f in [1, 2, 3]:
        fit, _, test = [ids[p.real[ids]] for ids in p.split(f)]
        ids = np.r_[fit, test]
        n = len(fit)
        base = 100 * p.b["B"][ids, 0]
        w = p.weights(fit)

        def error(target, source=None, substitute=None):
            y = score[ids][:, target].mean(1)
            x = context[ids]
            if source is not None:
                volume = series[ids][:, source].mean(1)
                if substitute is not None:
                    volume[n:] = substitute
                x = np.column_stack([x, np.log1p(volume)])
            residual = regress(x, (y - base)[:n], w, n)
            return abs((base[n:] + residual).clip(0, 100) - y[n:])

        full = list(range(4))
        estim = {"base": error(full), "oracle": error(full, full)}
        for k in ("J", "J0"):
            trials = []
            for seed in SEEDS:
                folder = DEST / f"{k}-{f}-{seed}"
                if sha(folder / "out.npz") != read(folder / "history.json")["predictions"]:
                    raise ValueError("Changed task")
                with np.load(folder / "out.npz") as z:
                    np.testing.assert_array_equal(test, z["ids"])
                    trials.append(z["total"])
            estim[k] = error(full, full, np.mean(trials, 0))
        halves = np.array(
            [
                [error(pair), error(pair, pair), error(pair, sorted(set(full) - set(pair)))]
                for pair in combinations(full, 2)
            ]
        )
        estim.update(dict(zip(("base2", "same", "other"), halves.mean(0))))
        for k, v in estim.items():
            result.setdefault(k, {})
            for g in set(p.group[test]):
                result[k][str(g)] = float(v[p.group[test] == g].mean())
    gains = {}
    for a, b in [
        ("base", "oracle"),
        ("base", "J"),
        ("base", "J0"),
        ("base2", "same"),
        ("base2", "other"),
        ("other", "same"),
    ]:
        gains[a + "-" + b] = old.interval([result[a][g] - result[b][g] for g in names], boot)
    avg = {k: float(np.mean(list(x.values()))) for k, x in result.items()}
    (OUT / "oracle.json").write_text(
        json.dumps(dict(summary=avg, gains=gains, cities=result), indent=2, allow_nan=False)
    )
    print(avg, gains)


if __name__ == "__main__":
    run()
