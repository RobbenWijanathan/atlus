"""Is effective short-lane exposure learnable from drawings on excluded cities? CPU only."""

import json
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from catboost import CatBoostClassifier
from .p7_evaluate import Panel, ROOT, draws, old, read, sha
from .p7_storage import A, ledger
from .phase6d_stats import Cities
from .phase6d_proxies import auc


def design(m):
    """All inference features come from the source graph, with no observed loads."""
    a = m["arc"]
    s, d = m["src"], m["dst"]
    edge = m["edge"]
    # No bearing, coordinates, route flow, exposure, or movement volume.
    values = [a[:, [0, 1, 3, 4, *range(11, 22)]]]
    for i, j in [(s, d), (d, s)]:
        x = np.column_stack([edge[:, :5], a[j, 0]])
        count = np.bincount(i, minlength=len(a))
        total = np.zeros((len(a), x.shape[1]))
        lo = np.full_like(total, np.inf)
        hi = np.full_like(total, -np.inf)
        np.add.at(total, i, x)
        np.minimum.at(lo, i, x)
        np.maximum.at(hi, i, x)
        lo[count == 0] = hi[count == 0] = 0
        values.extend([count[:, None], total / np.maximum(1, count[:, None]), lo, hi])
    return np.ascontiguousarray(np.column_stack(values), dtype="f")


def dataset(p, ids):
    storage = {r["key"]: r for r in read(ROOT / "storage.json")["data"]}
    records = {}
    for i in ids:
        r = p.rows[i]
        h = r["bank_ids"][1][0]
        bank = A / "banks" / (h + ".zip")
        if sha(bank) != ledger()[h]["sha"]:
            raise ValueError(h)
        with np.load(p.paths[i]) as z:
            X = design(dict(z))
            w = z["arc"][:, 22].astype("d")
        lengths = np.full(len(X), np.nan)
        with zipfile.ZipFile(bank) as z:
            for e in ET.fromstring(z.read("base.net.xml")).findall("edge"):
                name = e.get("id")
                if name.startswith("e"):
                    lengths[int(name[1:])] = float(e.find("lane").get("length"))
        if not np.isfinite(lengths).all() or w.sum() <= 0:
            raise ValueError("Unverified lane")
        y = (lengths < 7.5).astype("i4")
        target = storage[r["key"]]["external_short"]
        np.testing.assert_allclose(target, w @ y / w.sum())
        records[i] = (X, y, w / w.sum(), target, storage[r["key"]]["source_short"])
    return records


def estimate(p, data, fit, test):
    if set(p.group[fit]) & set(p.group[test]):
        raise ValueError("Nested split overlap")
    x = np.concatenate([data[i][0] for i in fit])
    y = np.concatenate([data[i][1] for i in fit])
    weights = np.concatenate(
        [
            np.full(len(data[i][1]), u * len(y) / len(data[i][1]))
            for i, u in zip(fit, p.weights(fit))
        ]
    )
    model = CatBoostClassifier(
        iterations=250,
        depth=5,
        learning_rate=0.08,
        l2_leaf_reg=5,
        random_seed=71,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y, sample_weight=weights)
    return np.array(
        [data[i][2] @ model.predict_proba(data[i][0], thread_count=3)[:, 1] for i in test]
    )


def regress(x, y, w, n):
    centered = x - w @ x[:n]
    scale = np.sqrt(w @ centered[:n] ** 2)
    z = centered / np.maximum(scale, 1e-7)
    t = z[:n].T * w
    mu = w @ y
    return mu + z[n:] @ np.linalg.solve(t @ z[:n] + 0.1 * np.eye(x.shape[1]), t @ (y - mu))


def run():
    p = Panel()
    data = dataset(p, np.flatnonzero(p.real))
    records = []
    for f in (1, 2, 3):
        fit, _, test = p.split(f)
        fit, test = [i[p.real[i]] for i in (fit, test)]
        ids = np.r_[fit, test]
        w = p.weights(fit)
        source = np.array([data[i][4] for i in ids])
        inner = np.full(len(fit), np.nan)
        groups = np.unique(p.group[fit])
        for k in range(3):
            excluded = np.isin(p.group[fit], groups[k::3])
            inner[excluded] = estimate(p, data, fit[~excluded], fit[excluded])
        predicted = np.r_[inner, estimate(p, data, fit, test)]
        if not np.isfinite(predicted).all():
            raise ValueError("Missing crossfit")
        static = 100 * p.b["B"][ids, 0]
        base = np.column_stack([[p.rows[i]["width"] for i in ids], static, p.b["B"][ids, 1]])
        y = np.c_[100 * p.y[fit, 1, 0] - static[: len(fit)], p.risk[fit, 1]]
        prior = w @ np.array([data[i][3] for i in fit])
        output = {
            k: regress(x, y, w, len(fit))
            for k, x in [
                ("base", base),
                ("source", np.c_[base, source]),
                ("proxy", np.c_[base, predicted]),
            ]
        }
        for j, i in enumerate(test):
            r = p.rows[i]
            h = np.array(r["repeat_risk"])[2:, 1]
            truth = 100 * np.mean(np.array(r["repeat_y"])[2:, 1, 0])
            row = dict(
                key=r["key"],
                city=r["group"],
                width=r["width"],
                fold=f,
                rate=float(h.mean()),
                actual=data[i][3],
                source=data[i][4],
                proxy=float(predicted[len(fit) + j]),
                prior=float(prior),
            )
            for k, z in output.items():
                point = np.clip(z[j, 0] + 100 * p.b["B"][i, 0], 0, 100)
                row[k + "_mae"] = float(abs(point - truth))
                row[k + "_brier"] = float(np.mean((h - np.clip(z[j, 1], 0, 1)) ** 2))
            for k in ("prior", "source", "proxy"):
                row[k + "_error_pp"] = 100 * abs(row[k] - row["actual"])
            records.append(row)
        print("nested fold", f, len(records), flush=True)
    assert len({r["key"] for r in records}) == len(records) == 57
    names = sorted({r["city"] for r in records})
    boot = draws(p, names)
    rows = {
        k: np.array([np.mean([r[k] for r in records if r["city"] == g]) for g in names])
        for k in records[0]
        if k.endswith(("_mae", "_brier", "_error_pp"))
    }
    summary = {k: float(x.mean()) for k, x in rows.items()}
    gains = {
        k: old.interval(x - rows["proxy_" + k.split("_", 1)[1]], boot)
        for k, x in rows.items()
        if not k.startswith("proxy_")
    }
    ranking = {}
    for width in [None, 2.5, 5.0]:
        a = [r for r in records if width is None or r["width"] == width]
        city = Cities([r["city"] for r in a])
        rate = np.array([r["rate"] for r in a])
        scores = {k: np.array([r[k] for r in a]) for k in ("actual", "proxy", "source")}
        ranks = {k: auc(x, rate, city) for k, x in scores.items()}

        def bootauc(v):
            diff = v[:, None] - v[None, :]
            pos = city.boot * rate
            neg = city.boot * (1 - rate)
            den = pos.sum(1) * neg.sum(1)
            num = ((pos @ ((diff > 0) + 0.5 * (diff == 0))) * neg).sum(1)
            return num[den > 0] / den[den > 0]

        ranks["gain_ci"] = np.percentile(
            bootauc(scores["proxy"]) - bootauc(scores["source"]), [2.5, 97.5]
        ).tolist()
        ranking[str(width)] = ranks
    (ROOT / "geometry.json").write_text(
        json.dumps(
            dict(summary=summary, gains=gains, ranking=ranking, rows=records),
            indent=2,
            allow_nan=False,
        )
    )
    print(summary, ranking["None"])


if __name__ == "__main__":
    run()
