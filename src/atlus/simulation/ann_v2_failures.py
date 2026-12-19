"""Post hoc R1 development diagnostics. No fitting, new draws or confirmation access."""

import csv
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .ann_v2_bundle import open_bundle, POLICIES, LOADS
from .ann_v2_train import PRIMARY, BASELINES, SEEDS, experiment
from .ann_v2_r1_cli import recovery
from .evaluate_v2 import group_means, predictions, metrics

BASE = Path("dataset/outputs/colab-v2/r1")
DATA = Path("dataset/outputs/simulation/catalog/ann_inbound_r1")
REPORT = Path("dataset/reports/mobility_data_pilot")
PREFIX = "ann_v2_failures_r1"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load():
    rows = open_bundle(DATA)
    require(len(rows) == 102 and all(r["role"] == "development" for r in rows), "Wrong cohort")
    groups = np.array([r["group"] for r in rows])
    require(len(set(groups)) == 96, "Wrong group count")
    y = np.stack([np.load(DATA / r["city"] / "y.npz")["labels"] for r in rows])
    jobs = json.loads((BASE / "transfer/jobs.json").read_bytes())
    ref = json.loads((REPORT / "ann_v2_results_r1.json").read_bytes())["results"]
    pred = {}
    with tempfile.TemporaryDirectory(dir=BASE) as temp:
        path = Path(temp) / "prior.bin"
        done, spec = recovery(BASE / "returned", jobs, path)
        require(
            sum(n for name, n in jobs if name in done) == 80
            and spec == experiment(DATA, False, 100, 0.001),
            "Wrong fits",
        )
        with zipfile.ZipFile(path) as z:
            z.extractall(temp)
        for k in PRIMARY:
            runs = np.stack(
                [
                    predictions(Path(temp), spec, rows, k, s)
                    for s in ([0] if k in BASELINES else SEEDS)
                ]
            )
            m, _ = metrics(y, runs.mean(0), groups)
            for field in ("high_rmse", "low_mae", "inbound_mae", "brier"):
                np.testing.assert_allclose(m[field], ref[k][field], atol=1e-7)
            pred[k] = runs[..., 0] * 100
    return rows, groups, y, pred


def evidence(rows, y):
    ids = {r["city"]: i for i, r in enumerate(rows)}
    seen = np.zeros(y.shape[:-1], bool)
    names = ("arrived", "running", "waiting", "no_path", "standstill", "flat", "peak_waiting")
    fields = {k: np.full((len(rows), 8, 2), np.nan) for k in names}
    with (REPORT / "ann_inbound_v2_runs.csv").open() as src:
        for r in csv.DictReader(src):
            if r["policy"] == "LFA":
                continue
            i = ids[r["city_id"]]
            require(r["group"] == rows[i]["group"] and int(r["fold"]) == rows[i]["fold"], "Fold")
            q = int(r["load"])
            p, b, s = POLICIES.index(r["policy"]), int(r["bank"]) - 1, int(r["engine"]) - 1
            idx = i, p, LOADS.index(q), b, s
            require(not seen[idx] and b in (0, 1) and s in (0, 1), "Repeated run")
            seen[idx] = True
            count = [int(r[k]) for k in names[:4]]
            require(sum(count) == q and min(count) >= 0, "Conservation")
            np.testing.assert_allclose(
                y[idx], [float(r["points"]) / 100, (count[1] + count[2]) / q >= 0.1], atol=1e-10
            )
            if q == 4000 and s == 0:
                for k in fields:
                    fields[k][i, p, b] = float(r[k])
    require(np.array_equal(seen, np.isfinite(y[..., 0])) and seen.sum() == 4464, "Label coverage")
    return fields


def exposure(x, y, j, p):
    """Share of planned probe journeys touching a particular set of roads."""
    ids = x[p + "paths"]
    ptr = x[p + "path_ptr"]

    def hit(mask):
        prefix = np.r_[0, np.cumsum(mask[ids], dtype=np.int64)]
        return np.mean(np.diff(prefix[ptr]) > 0)

    a, b = y["halted"][j, 3, :, 0]
    flow = x[p + "road"][:, -1]
    # Compare matched road counts for the busiest static roads.
    order = np.argsort(-flow, kind="stable")
    m = a > 0.8
    match = np.zeros_like(m)
    match[order[: m.sum()]] = True
    t = x[p + "turn"]
    i, k, priority = x[p + "conflicts"].T
    opp = np.bincount(i, weights=t[k, -1] * priority, minlength=len(t))
    # Relative burden only. No discharge capacity or timing calibration assumed.
    q = x[p + "route"][:, -1].sum()
    z = t[:, -1] * opp / q**2
    sig = t[:, 4] > 0
    ratio = np.divide(t[:, -1], t[:, 11] * q, out=np.zeros(len(t)), where=sig)
    return dict(
        b1_hot=hit(m),
        b2_hot=hit(b > 0.8),
        b1_moderate=hit(a > 0.6),
        b1_extreme=hit(a > 0.9),
        b1_hot_count=m.sum(),
        b1_flow_match=hit(match),
        b1_hot_repeat=(m & (b > 0.8)).sum(),
        yield_burden=z.sum(),
        max_yield=z.max(initial=0),
        max_signal=ratio.max(initial=0),
    )


def diagnostic(v, pred, y, g):
    def gm(x):
        return group_means(x, g)

    def rms(x):
        return np.sqrt(gm(x * x).mean())

    def sd(x):
        return rms(x - gm(x).mean())

    def corr(x, z):
        return float(spearmanr(gm(x), gm(z)).statistic) if np.ptp(gm(x)) > 0 else None

    lo = y[:, :, 0, 0, 0, 0].mean(1) * 100
    hi = v["service"].mean(1)
    out = dict(drop_mean=gm(lo - hi).mean(), drop_sd=sd(lo - hi), models={}, exposure={})
    errors = {}
    for k, x in pred.items():
        l, h = x.mean((0, 2))[:, [0, 3]].T
        e = errors[k] = h - hi
        d = (l - h) - (lo - hi)
        out["models"][k] = dict(
            drop_mean=gm(l - h).mean(),
            drop_sd=sd(l - h),
            drop_rank=corr(l - h, lo - hi),
            drop_rmse=rms(d),
            low_mse=rms(l - lo) ** 2,
            drop_mse=rms(d) ** 2,
            cross=-2 * gm((l - lo) * d).mean(),
            high_mse=rms(e) ** 2,
            error_by_control={
                q: rms((x.mean(0)[:, sl, 3] - v["service"][:, sl]).mean(1))
                for q, sl in [("priority", slice(4)), ("signal", slice(4, None))]
            },
        )
    out["paired"] = {}
    for k, h in [("trees", "cnn"), ("road", "route"), ("cnn", "route")]:
        out["paired"][k + "_" + h] = dict(
            rank=corr(errors[k], errors[h]),
            rms_prediction_gap=rms(errors[k] - errors[h]),
            same_direction=gm((errors[k] * errors[h] > 0).astype(float)).mean(),
        )
    b2 = v["bank2"].mean(1)
    for field in (
        "b1_hot",
        "b1_moderate",
        "b1_extreme",
        "b1_hot_count",
        "b1_flow_match",
        "top_share",
        "peak_flow_per_space",
        "max_flow_share",
        "max_signal",
        "yield_burden",
        "max_yield",
        "direct",
        "reach",
        "signal_visits",
        "arcs",
        "turns",
    ):
        f = v[field].mean(1)
        out["exposure"][field] = dict(
            service=corr(f, b2),
            **{k: corr(f, v[k].mean(1) - b2) for k in ("trees", "cnn", "road", "route")},
        )
    out["quartiles"] = []
    for ix in np.array_split(np.argsort(gm(v["b1_hot"].mean(1))), 4):
        out["quartiles"].append(
            {
                k: gm(v[k].mean(1))[ix].mean()
                for k in ("b1_hot", "bank2", "trees", "cnn", "road", "route")
            }
        )
    return out


def static(row):
    out = []
    with np.load(DATA / row["city"] / "x.npz") as x, np.load(DATA / row["city"] / "y.npz") as y:
        for j, p in enumerate(POLICIES):
            road, turn, route = (x[p + k] for k in ("road", "turn", "route"))
            flow = road[:, -1].astype(float)
            share = flow / flow.sum()
            hot = y["halted"][j, 3, :, 0] > 0.8
            ok = route[:, 2] == 0
            out.append(
                dict(
                    **exposure(x, y, j, p),
                    arcs=len(road),
                    short_share=(road[:, 0] < 30).mean(),
                    reach=ok.mean(),
                    turns=route[ok, 6].mean(),
                    direct=route[ok, 7].mean(),
                    top_share=x[p + "context"].ravel()[-2],
                    concentration=share @ share,
                    max_flow_share=flow.max() / (route[:, -1].sum()),
                    peak_flow_per_space=(flow / road[:, 15]).max(),
                    signal_visits=(turn[:, 4] * turn[:, -1]).sum() / route[:, -1].sum(),
                    persistent_links=hot.all(0).sum(),
                    persistent_flow_share=share[hot.all(0)].sum(),
                )
            )
    return {k: np.array([float(a[k]) for a in out]) for k in out[0]}


def write(suffix, rows):
    with (REPORT / (PREFIX + suffix + ".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contrasts(v):
    # Factorial main effects in service points, averaging the other two factors.
    return {
        name: v[:, mask].mean(1) - v[:, ~mask].mean(1)
        for j, name in enumerate(("signal", "speed", "restriction"))
        for mask in [np.array([p[j] == "SHR"[j] for p in POLICIES])]
    }


def controls(rows, v, g):
    """Verify matched demand, timing and routes from the existing cell ledger."""
    records = {}
    for r in rows:
        for bank in (1, 2):
            for p in (*POLICIES, "LFA"):
                file = (
                    DATA.parent
                    / "inbound_v2_01"
                    / r["city"]
                    / f"{p}_q4000_b{bank}_s1"
                    / "verified.json"
                )
                x = json.loads(file.read_bytes())
                c = x["cell"]
                require(
                    (c["city_id"], c["policy"], c["load"], c["bank"], c["engine"])
                    == (r["city"], p, 4000, bank, 1),
                    "Wrong record",
                )
                records[r["city"], p, bank] = x
    for city, p, b in records:
        if p[0] == "S":
            continue
        a = records[city, p, b]
        z = records[city, ("PFA" if p == "LFA" else "S" + p[1:]), b]
        for k in ("requests.csv", "routes.xml", "drivers.xml"):
            require(a["hashes"][k] == z["hashes"][k], "Different " + k)
        require(a["cell"]["driver_seed"] == z["cell"]["driver_seed"], "Different driver")
    out = {}
    for control in ("P", "S", "L"):
        items = [x["record"] for (_, p, _), x in records.items() if p[0] == control]
        severe = np.array([x["backlog"] >= 0.1 for x in items])
        stopped = np.array([bool(x["standstill"]) for x in items])
        out[control] = dict(
            cells=len(items),
            severe=int(severe.sum()),
            stopped=int(stopped.sum()),
            both=int((severe & stopped).sum()),
        )

    def agg(x):
        return float(group_means(x, g).mean())

    for name in ("service", "arrived", "completed_loss", "no_path", "running", "waiting"):
        out[name] = [agg(v[name][:, :4]), agg(v[name][:, 4:])]
    out["legacy"] = agg(
        np.array(
            [
                np.mean([records[r["city"], "LFA", b]["record"]["points"] for b in (1, 2)])
                for r in rows
            ]
        )
    )
    out["priority_fixed"] = agg(v["service"][:, 0])
    out["signal_fixed"] = agg(v["service"][:, 4])
    out["models"] = {}
    for k in PRIMARY:
        e = v[k] - v["service"]
        out["models"][k] = dict(
            priority_bias=agg(e[:, :4]),
            signal_bias=agg(e[:, 4:]),
            same_sign_14=sum(
                int(abs(z.mean()) > 10 and ((z * z.mean() > 0).sum() >= 14))
                for z in np.stack([v[k] - v["bank1"], v[k] - v["bank2"]], axis=-1)
            ),
            large=int((abs(e.mean(1)) > 10).sum()),
        )
    return out


def run():
    rows, g, y, pred = load()
    f = evidence(rows, y)
    st = [static(r) for r in rows]
    features = {k: np.stack([x[k] for x in st]) for k in st[0]}
    banks = 100 * y[:, :, 3, :, 0, 0]
    truth = banks.mean(2)
    values = {k: v.mean(2) for k, v in f.items()}
    values.update(features)
    values.update(
        service=truth,
        bank1=banks[:, :, 0],
        bank2=banks[:, :, 1],
        completed_loss=100 * values["arrived"] / 4000 - truth,
    )
    for k, v in pred.items():
        values[k] = v[:, :, :, 3].mean(0)
        values[k + "_seed_sd"] = v[:, :, :, 3].mean(2).std(0)[:, None].repeat(8, 1)
    pol = []
    maps = []
    for i, r in enumerate(rows):
        info = dict(city=r["city"], group=r["group"], fold=r["fold"])
        for j, p in enumerate(POLICIES):
            pol.append(
                dict(
                    **info,
                    policy=p,
                    **{k: v[i, j] for k, v in values.items() if not k.endswith("_sd")},
                )
            )
        a = {k: v[i].mean() for k, v in values.items()}
        for k in PRIMARY:
            e = values[k][i, :, None] - banks[i]
            a[k + "_error"] = e.mean()
            a[k + "_same_sign"] = int((e * e.mean() > 0).sum())
            a[k + "_seed_range"] = np.ptp(pred[k][:, i, :, 3].mean(1))
        maps.append(dict(**info, **a))
    write("_maps", maps)
    write("_policies", pol)
    info = analyze(g, values, pred, y)
    info["diagnostic"] = diagnostic(values, pred, y, g)
    info["controls"] = controls(rows, values, g)
    for res in info["models"].values():
        res["selected_cities"] = [rows[i]["city"] for i in res["selected"]]
    (REPORT / (PREFIX + ".json")).write_text(
        json.dumps(info, indent=2, allow_nan=False, default=float) + "\n", encoding="utf8"
    )


def analyze(g, v, pred, y):
    def gm(x):
        return group_means(x, g)

    def rms(x):
        return np.sqrt(gm(x * x).mean())

    def sd(x):
        return rms(x - gm(x).mean())

    def rho(x, z):
        return float(spearmanr(x, z).statistic) if np.ptp(x) > 0 and np.ptp(z) > 0 else None

    t = v["service"]
    tc = contrasts(t)
    t0 = t.mean(1)
    b1, b2 = (v[k].mean(1) for k in ("bank1", "bank2"))
    engine = y[:, :, 3, :, :, 0].mean((1, 2)) * 100
    mask = np.isfinite(engine[:, 1])
    out = dict(
        observed_sd=sd(t0),
        driver_panel=int(mask.sum()),
        driver_difference_rms=np.sqrt(
            group_means(np.diff(engine[mask], axis=1) ** 2, g[mask]).mean()
        ),
        bank_difference_rms=rms(b1 - b2),
        models={},
    )
    for k, x in pred.items():
        z = v[k]
        z0 = z.mean(1)
        e = z0 - t0
        # Pick one map per group on first bank, never on the second.
        ix = np.array(
            [max(np.where(g == a)[0], key=lambda i: abs(z0[i] - b1[i])) for a in np.unique(g)]
        )
        ix = ix[np.argsort(abs(z0[ix] - b1[ix]))[-10:][::-1]]
        test = z0[ix] - b2[ix]
        pc = contrasts(z)
        eff = {}
        for name, a in tc.items():
            h = pc[name]
            eff[name] = dict(
                observed=gm(a).mean(),
                predicted=gm(h).mean(),
                observed_sd=sd(a),
                predicted_sd=sd(h),
                error=rms(h - a),
                mean_only_error=sd(a),
                rank=rho(gm(a), gm(h)),
            )
        res = dict(
            high=rms(e),
            pred_sd=sd(z0),
            rank=rho(gm(z0), gm(t0)),
            within_policy_error=rms(z - t - e[:, None]),
            individual_policy_error=rms(z - t),
            selected=ix.tolist(),
            bank1_mae=abs(z0[ix] - b1[ix]).mean(),
            bank2_mae=abs(test).mean(),
            same_sign=int((test * (z0[ix] - b1[ix]) > 0).sum()),
            repeat_over_10=int(((abs(test) >= 10) & (test * (z0[ix] - b1[ix]) > 0)).sum()),
            policy=eff,
            seed_rms=np.sqrt(gm(x[:, :, :, 3].mean(2).var(0)).mean()),
            load_rmse=[],
            residual_ranks={},
        )
        for j in range(4):
            obs = t0 if j == 3 else 100 * y[:, :, j, 0, 0, 0].mean(1)
            res["load_rmse"].append(rms(x[:, :, :, j].mean((0, 2)) - obs))
        for name, a in v.items():
            if name in PRIMARY or name.endswith("_sd"):
                continue
            z1 = gm(a.mean(1))
            res["residual_ranks"][name] = [rho(z1, gm(e)), rho(z1, gm(abs(e)))]
        out["models"][k] = res
    return out


if __name__ == "__main__":
    run()
