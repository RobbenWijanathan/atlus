"""Paired, whole-city development analysis. No reserve access. Scores displayed in points."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .p7_data import Panel, ROOT, GPU, decode, sha
from . import phase6_evaluate as old
from .phase5_evaluate import groups, aggregate

SEED = 71071


def read(p):
    return json.loads(p.read_bytes())


def folder(kind, f):
    root = ROOT / "fits" if kind in "TW" else (ROOT / "gpu" if f == 1 else GPU)
    return root / f"B{kind}{f}-71"


def gather(p, kind):
    raw = np.full((p.n, 4), np.nan)
    q = np.full_like(p.risk, np.nan)
    time = np.full_like(p.time, np.nan)
    perturb = {k: raw.copy() for k in ("local", "zero")} if kind == "Q" else {}
    hist = []
    for f in range(1, 4):
        path = folder(kind, f)
        h = read(path / "history.json")
        fname = path / "predictions.npz"
        if h["signature"][:2] != [p.signature, path.name] or sha(fname) != (
            h["files"][fname.name] if kind in "TW" else h["predictions"]
        ):
            raise ValueError("Invalid receipt " + path.name)
        if kind == "Q" and h["init"] != read(folder("L", f) / "history.json")["init"]:
            raise ValueError("Unpaired initialization")
        with np.load(fname) as z:
            idx = z["ids"]
            np.testing.assert_array_equal(idx, p.split(f)[2])
            if np.isfinite(raw[idx]).any() or any(not np.isfinite(z[k]).all() for k in z.files):
                raise ValueError("Coverage or outputs")
            raw[idx], q[idx] = z["raw"], z["risk"]
            if kind in "LQ":
                time[idx] = z["time"]
            for k in perturb:
                perturb[k][idx] = z[k]
        hist.append(
            dict(
                best=h["best"],
                duration=h.get("epoch"),
                reason=h.get("done"),
                seconds=float(np.sum(h["seconds"])),
                version=h["signature"][-4:] if kind in "GLQ" else h["signature"][2],
            )
        )

    def score(r, project=True):
        return 100 * decode(r, p.b["B"], p.profile, project)

    return (
        (score(raw), q.clip(0, 1), score(raw, False)),
        time,
        {k: score(a) for k, a in perturb.items()},
        hist,
    )


def draws(p, names):
    fold = {r["group"]: r["roles"].index("assess") for r in p.rows}
    rng = np.random.default_rng(SEED)
    ix = np.array([fold[k] for k in names])
    return np.column_stack(
        [rng.choice(np.flatnonzero(ix == f), (10000, int((ix == f).sum()))) for f in range(3)]
    )


def bank_view(p, section):
    for i in np.flatnonzero(p.real):
        r = p.rows[i]
        y = np.array(r["repeat_y"][section])
        z = np.array(r["repeat_risk"][section])
        p.y[i], p.risk[i], p.time[i] = y.mean(0), z.mean(0), np.mean(r["repeat_time"][section], 0)
        r["banks"] = len(y)


def nested(p, pred, ids, names, boot):
    # Resample each city's districts independently, sharing bank indices across models and loads.
    rng = np.random.default_rng(SEED + 1)
    truth = np.array([p.rows[i]["repeat_y"][2:] for i in ids]) * 100
    methods = list(pred)
    ys = np.array([pred[k][0][ids, :, 0] for k in methods])
    values = np.zeros((len(methods), len(boot), 2))
    for g, name in enumerate(names):
        rows, cols = np.where(boot == g)
        idx = np.flatnonzero(p.group[ids] == name)
        for i in idx:
            choices = rng.integers(4, size=(len(rows), 4))
            y = truth[i, choices, :, 0].mean(1)
            err = abs(ys[:, i, None, :] - y)
            for a, out in zip(err, values):
                np.add.at(out, rows, a / (len(idx) * len(names)))
    if "Q" not in pred:
        return {}
    result = {}
    for k, v in zip(methods, values):
        dif = v - values[methods.index("Q")]
        result[k] = dict(
            high=np.percentile(dif[:, 1], [2.5, 97.5]).tolist(),
            overall=np.percentile(dif.mean(1), [2.5, 97.5]).tolist(),
        )
    return result


def warnings(p, ids, q, real, scores):
    vals = []
    for i in ids:
        r = p.rows[i]
        if real:
            z = np.asarray(r["repeat_risk"][2:])
        else:
            z = np.array(
                [
                    [
                        scores[a]["completion"] - scores[b]["completion"] >= 10 - 1e-9,
                        scores[b]["state"] == "standstill",
                    ]
                    for a, b in zip(*r["bank_ids"], strict=True)
                ]
            )
        np.testing.assert_allclose(z.mean(0), p.risk[i])
        vals.append(z.astype(bool))
    w = np.concatenate(
        [np.full(len(z), weight / len(z)) for weight, z in zip(p.weights(ids), vals)]
    )
    actual = np.concatenate(vals)
    flag = np.repeat(q[ids] >= 0.20, [len(z) for z in vals], 0)
    result = {}
    for k, a, b in [
        ("E", actual[:, 0], flag[:, 0]),
        ("H", actual[:, 1], flag[:, 1]),
        ("union", actual.any(1), flag.any(1)),
    ]:

        def frac(u, v):
            return float(w[u].sum() / w[v].sum()) if w[v].sum() else None

        result[k] = dict(
            tp=int(sum(a & b)),
            fp=int(sum(~a & b)),
            fn=int(sum(a & ~b)),
            tn=int(sum(~a & ~b)),
            recall=frac(a & b, a),
            precision=frac(a & b, b),
            specificity=frac(~a & ~b, ~a),
        )
    return result


def evaluate(tree_only=False):
    p = Panel()
    previous = old.Panel()
    if [r["key"] for r in p.rows] != [r["key"] for r in previous.rows]:
        raise ValueError("Historical alignment")
    scores = read(old.A / "verified.json")
    pred = old.references(p)
    pred.update({"old" + k: old.collect(previous, k) for k in "GT"})
    fitted = {}
    curves = {}
    changes = {}
    for k in "TW" if tree_only else "TWGLQ":
        pred[k], curves[k], pert, fitted[k] = gather(p, k)
        changes.update(pert)
    realids = np.flatnonzero(p.real)
    short = np.zeros(p.n)
    for i in realids:
        with np.load(p.paths[i]) as z:
            short[i] = np.average(z["arc"][z["live"], 0] < 7.5, weights=z["route"])
    report = dict(signature=p.signature, histories=fitted, sensitivity={})
    for section, s in [
        ("original", slice(0, 2)),
        ("combined", slice(None)),
        ("fresh", slice(2, None)),
    ]:
        bank_view(p, s)
        report["sensitivity"][section] = {
            k: aggregate(groups(p, v[0], True)) for k, v in pred.items()
        }
    details = []
    for real, name in [(True, "real"), (False, "synthetic")]:
        ids = np.flatnonzero(p.profile & (p.real == real))
        names = sorted(set(p.group[ids]))
        boot = draws(p, names)
        results = {}
        contrasts = {}
        for k, (y, q, raw) in pred.items():
            by = groups(p, y, real)
            r = results[k] = dict(
                summary=aggregate(by),
                groups=by,
                pre=aggregate(groups(p, raw, real)),
                projection_changes=int(np.sum(np.max(abs(y[ids] - raw[ids]), axis=(1, 2)) > 1e-6)),
                folds=[aggregate(groups(p, y, real, p.roles[:, f] == "assess")) for f in range(3)],
            )
            if k != "static":
                r["risk"] = old.risks(p, ids, q, pred["mean"][1], by, boot)
                r["warnings"] = warnings(p, ids, q, real, scores)
            if k in ("L", "Q"):
                for g in names:
                    ix = ids[p.group[ids] == g]
                    err = abs(curves[k][ix] - p.time[ix]) * 100
                    for j, key in enumerate(("running", "halted", "waiting")):
                        by[g][key] = float(err[:, :, j].mean())
                r["time_mae_pp"] = np.mean(
                    [
                        abs(
                            curves[k][ids[p.group[ids] == g]] - p.time[ids[p.group[ids] == g]]
                        ).mean(0)
                        * 100
                        for g in names
                    ],
                    0,
                ).tolist()
            if not real:
                r["decisions"] = old.edits(p, ids, y, scores)
                r["edit_bias"] = float(
                    np.mean(
                        [
                            (
                                (y[ix[1::2], :, 0] - y[ix[::2], :, 0])
                                - 100 * (p.y[ix[1::2], :, 0] - p.y[ix[::2], :, 0])
                            ).mean()
                            for g in names
                            for ix in [ids[p.group[ids] == g]]
                        ]
                    )
                )
            else:
                for i in ids:
                    row = p.rows[i]
                    details.append(
                        dict(
                            city=row["group"],
                            km=row["width"],
                            fold=row["roles"].index("assess") + 1,
                            method=k,
                            short_visit_fraction=short[i],
                            observed_H=p.risk[i, 1],
                            predicted_H=q[i, 1] if k != "static" else "",
                            low=100 * p.y[i, 0, 0],
                            pred_low=y[i, 0, 0],
                            high=100 * p.y[i, 1, 0],
                            pred_high=y[i, 1, 0],
                            completion=100 * p.y[i, 1, 1],
                            pred_completion=y[i, 1, 1],
                        )
                    )
            slices = {
                "width_" + str(v): np.array([a["width"] == v for a in p.rows])
                for v in set(p.rows[i]["width"] for i in ids)
            }
            if real:
                slices.update(
                    short=short > 0,
                    no_short=short == 0,
                    any_H=p.risk[:, 1] > 0,
                    all_H=p.risk[:, 1] == 1,
                    no_H=p.risk[:, 1] == 0,
                )
            else:
                slices.update(
                    {
                        f: np.array([a["family"] == f for a in p.rows])
                        for f in set(p.rows[i]["family"] for i in ids)
                    }
                )
            r["slices"] = {n: aggregate(groups(p, y, real, mask)) for n, mask in slices.items()}
        for ref, challenger in [("T", "W"), ("oldT", "T"), ("oldG", "G"), ("G", "L")] + [
            (k, "Q") for k in pred if k != "Q"
        ]:
            if challenger not in results:
                continue
            a, b = [results[k]["groups"] for k in (ref, challenger)]
            keys = set(a[names[0]]) & set(b[names[0]]) - {
                "tp",
                "fp",
                "fn",
                "tn",
                "zero",
                "coverage",
            }
            contrasts[ref + "-" + challenger] = {
                key: old.interval([a[g][key] - b[g][key] for g in names], boot)
                for key in sorted(keys)
            }
        report[name] = dict(
            models=results,
            gains=contrasts,
            interventions={k: aggregate(groups(p, v, real)) for k, v in changes.items()},
        )
        if real and not tree_only:
            report[name]["nested_ci"] = nested(p, pred, ids, names, boot)
        for k, r in results.items():
            m = r["summary"]
            print(
                name,
                k,
                *[round(m[a], 3) for a in ("service", "high", "completion", "p90")],
                round(m.get("edit", 0), 3),
                flush=True,
            )
    dest = ROOT / ("trees" if tree_only else "comparison")
    dest.mkdir(exist_ok=True)
    with (dest / "districts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    (dest / "analysis.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees", action="store_true")
    evaluate(parser.parse_args().trees)
