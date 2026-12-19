"""Grouped out-of-fold development comparisons. Outputs in 0–100 points."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .r4b_data import Panel, ROOT


def collect(panel, root, kind, seed=71):
    folds = []
    for fold in (1, 2, 3):
        name = f"T{fold}" if kind == "T" else f"{kind}{fold}-{seed}"
        folder = root / name
        with np.load(folder / "predictions.npz") as z:
            if not np.array_equal(z["ids"], panel.split(fold)[2]):
                raise ValueError("Invalid assessment ownership")
            folds.append(dict(z))
    order = np.argsort(np.concatenate([x["ids"] for x in folds]))
    out = {
        k: np.concatenate([x[k] for x in folds])[order].astype(float)
        for k in folds[0]
        if k != "ids"
    }
    for k, shape in [
        ("y", panel.y.shape),
        ("cell", panel.cell.shape),
        ("gross", panel.gross.shape),
        ("delta", panel.delta.shape),
    ]:
        if out[k].shape != shape or not np.isfinite(out[k]).all():
            raise ValueError("Bad predictions")
    return out


def by_base(p, ids, x, op=np.mean):
    return {k: op(x[ids[p.base[ids] == k]], axis=0) for k in np.unique(p.base[ids])}


def errors(p, pred):
    y, d = pred["y"], pred["delta"]
    residual = y - p.y
    diff = y[:, 1, 0] - y[:, 0, 0]
    gross = pred["gross"]
    regional = pred["cell"] - p.cell
    q = np.diff(y[:, :, 2]).ravel()
    changed = d - p.delta
    return {
        k: v * 100
        for k, v in dict(
            service=abs(residual[:, :, 0]).mean(1),
            edit=abs(changed),
            completion=abs(residual[:, :, 2]).mean(1),
            vehicle=abs(residual[:, :, 1]).mean(1),
            backlog=abs(residual[:, :, 3]).mean(1),
            cell=(abs(regional).mean(1) * p.weights).sum(1),
            cell_delta=(abs(regional[:, 1] - regional[:, 0]) * p.weights).sum(1),
            difference=abs(diff - p.delta),
            direct=abs(pred.get("direct", diff) - p.delta),
            inconsistency=abs(d - diff),
            gross=abs(gross - p.gross),
            gain=abs(gross - p.gross + changed) / 2,
            harm=abs(gross - p.gross - changed) / 2,
            bias=changed,
            service_bias=residual[:, :, 0].mean(1),
            completion_delta=abs(q - np.diff(p.y[:, :, 2]).ravel()),
        ).items()
    }


def report(p, pred):
    e = errors(p, pred)
    y, d, gross = pred["y"], pred["delta"], pred["gross"]
    total = y[:, :, 0].sum(1)
    bad = (
        (y < -1e-6).any((1, 2))
        | (y > 1 + 1e-6).any((1, 2))
        | (np.diff(y[:, :, :3], axis=2) < -1e-6).any((1, 2))
        | (gross + 1e-6 < abs(d))
        | (gross > np.minimum(total, 2 - total) + 1e-6)
    )
    q = np.diff(y[:, :, 2]).ravel()
    actual_q = np.diff(p.y[:, :, 2]).ravel()
    result = dict(
        violations=int(bad.sum()),
        gross_below_delta=int((gross + 1e-6 < abs(d)).sum()),
        gross_above_limit=int((gross > np.minimum(total, 2 - total) + 1e-6).sum()),
        slices={},
    )
    access = p.common[:, :, 3]
    conditional = np.divide(
        y[:, :, 2], p.common[:, :, 2], out=np.full_like(access, np.nan), where=p.common[:, :, 2] > 0
    )
    conditional = np.minimum(1, conditional)
    for name, mask in [
        ("tradeoff", (p.delta > 0) & (actual_q < 0)),
        ("severe", (p.delta >= 0.02) & (actual_q <= -0.02)),
    ]:
        result[name] = dict(
            n=int(mask.sum()),
            missed_completion_warning=int((mask & (q >= 0)).sum()),
            missed_joint=int((mask & ((q >= 0) | (d <= 0))).sum()),
        )
    groups = defaultdict(list)
    for i, row in enumerate(p.pairs):
        groups["full"].append(i)
        if p.primary[i]:
            groups["primary"].append(i)
            groups["primary_" + row["offered"]].append(i)
        if row["phase"] == "3f" and p.standard[i]:
            groups["stress_" + row["offered"]].append(i)
        for k in ("rule", "edit", "family", "km", "workload", "phase", "offered", "mixed"):
            groups[k + "_" + row[k]].append(i)
        groups["size_" + str(np.searchsorted([500, 1500], row["nodes"], side="right"))].append(i)
        groups["band_" + str(np.searchsorted([0.005, 0.02], abs(p.delta[i]), side="right"))].append(
            i
        )
        groups["sign_" + str(int(np.sign(p.delta[i])))].append(i)
    for key, idx in groups.items():
        ids = np.array(idx)
        values = np.column_stack([e[k] for k in ("service", "edit", "completion")])
        base = by_base(p, ids, values)
        stats = {k: float(p.average(ids, v[ids])) for k, v in e.items()}
        for j, (name, proxy) in enumerate(
            [("static_access", access), ("conditional_proxy", conditional)]
        ):
            err = abs(p.diagnostic[:, :, j] - proxy)
            keep = ids[np.isfinite(err[ids]).all(1)]
            stats[name + "_pairs"] = len(keep)
            stats[name] = float(100 * p.average(keep, err[keep].mean(1))) if len(keep) else None
        stats.update(
            bases=len(base),
            pairs=len(ids),
            p90=np.percentile(list(base.values()), 90, axis=0).tolist(),
            sign_accuracy=float(p.average(ids, np.sign(p.delta[ids]) == np.sign(d[ids]))),
            rmse=np.sqrt(
                p.average(
                    ids,
                    np.c_[
                        ((y[ids, :, 0] - p.y[ids, :, 0]) ** 2).mean(1), (d[ids] - p.delta[ids]) ** 2
                    ],
                )
            ).tolist(),
        )
        stats["rmse"] = [v * 100 for v in stats["rmse"]]
        if len(base) < 10:
            stats["individual"] = {k: v.tolist() for k, v in base.items()}
        if key in ("full", "primary"):
            for j, k in enumerate(("service", "edit", "completion")):
                stats["worst_" + k] = sorted(
                    ((b, float(v[j])) for b, v in base.items()), key=lambda r: -r[1]
                )[:10]
        result["slices"][key] = stats
    ids = np.flatnonzero(p.primary)
    index = defaultdict(list)
    for i in ids:
        index[p.pairs[i]["group"]].append(i)
    if any(len(v) != 2 for v in index.values()):
        raise ValueError("Missing load")
    rows = np.array(list(index.values()))
    result["index_mae"] = float(
        100 * p.average(rows[:, 0], abs((y[rows, :, 0] - p.y[rows, :, 0]).mean(1)).mean(1))
    )
    scores = np.c_[abs(y[:, :, 0] - p.y[:, :, 0]).max(1) * 100, e["edit"], e["completion_delta"]]
    result["primary_radius90"] = np.percentile(
        list(by_base(p, ids, scores, np.max).values()), 90, axis=0
    ).tolist()
    result["actionable_recommendations"] = (
        0  # No independent calibration or deployment support yet.
    )
    return result


def paired(p, ref, ann):
    ids = np.flatnonzero(p.primary)
    out = {}
    for key in ("service", "edit"):
        diff = np.array(list(by_base(p, ids, ref[key] - ann[key]).values()))
        samples = np.random.default_rng(414).choice(diff, (10000, len(diff))).mean(1)
        out[key] = dict(
            gain=float(diff.mean()),
            interval=np.quantile(samples, [0.025, 0.975]).tolist(),
            hurdle=max(0.5 if key == "service" else 0.1, 0.05 * p.average(ids, ref[key][ids])),
        )
    return out


def compare(p, t, c):
    return paired(p, errors(p, t), errors(p, c))


def references(p):
    static = p.common[:, :, :3]
    condition = np.empty_like(p.y)

    def key(i):
        return tuple(p.pairs[i][k] for k in ("rule", "workload", "offered"))

    for fold in (1, 2, 3):
        fit, _, test = p.split(fold)
        for i in test:
            ids = [j for j in fit if key(j) == key(i)]
            if not ids:
                raise ValueError("Missing condition")
            condition[i] = p.average(ids, p.y[ids].mean(1))
    scores = {}
    for name, mask in [("primary", p.primary), ("full", np.ones(len(p.pairs), bool))]:
        i = np.flatnonzero(mask)
        scores[name] = {
            k: float(100 * p.average(i, v[i]))
            for k, v in dict(
                static=abs(static[:, :, 0] - p.y[:, :, 0]).mean(1),
                static_edit=abs(np.diff(static[:, :, 0]).ravel() - p.delta),
                zero=abs(p.delta),
                condition=abs(condition[:, :, 0] - p.y[:, :, 0]).mean(1),
                static_completion=abs(static[:, :, 2] - p.y[:, :, 2]).mean(1),
                no_loss=abs(np.diff(p.y[:, :, 2]).ravel()),
            ).items()
        }
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--trees-only", action="store_true")
    parser.add_argument("--replicated", nargs="*", choices=["G", "V"], default=[])
    args = parser.parse_args()
    p = Panel(args.root)
    tree = collect(p, args.root, "T")
    refs = references(p)
    result = {"T": report(p, tree), "references": refs}
    static = p.common[:, :, 0]
    result["T"]["exploratory_gain_over_static"] = paired(
        p,
        dict(
            service=100 * abs(static - p.y[:, :, 0]).mean(1),
            edit=100 * abs(static[:, 1] - static[:, 0] - p.delta),
        ),
        errors(p, tree),
    )
    for value in result["T"]["exploratory_gain_over_static"].values():
        del value["hurdle"]
    if not args.trees_only:
        for kind in ("V", "G"):
            seeds = (71, 72, 73) if kind in args.replicated else (71,)
            runs = [collect(p, args.output, kind, seed) for seed in seeds]
            for seed, run in zip(seeds, runs):
                result[f"{kind}-{seed}"] = report(p, run)
            avg = {k: np.mean([x[k] for x in runs], axis=0) for k in runs[0]}
            r = report(p, avg)
            r["comparison"] = compare(p, tree, avg)
            full, t = r["slices"]["full"], result["T"]["slices"]["full"]
            for k, ref in [("service", ("static", "condition")), ("edit", ("static_edit", "zero"))]:
                c = r["comparison"][k]
                c["passes_screen"] = bool(
                    c["gain"] >= c["hurdle"]
                    and c["interval"][0] > 0
                    and r["slices"]["primary"][k] < min(refs["primary"][v] for v in ref)
                    and full["completion"] <= t["completion"] + 0.5
                    and full["p90"][0] <= t["p90"][0] + 1
                    and not r["violations"]
                )
            result[kind] = r
    file = args.output / ("tree-report.json" if args.trees_only else "comparison.json")
    file.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(file)


if __name__ == "__main__":
    main()
