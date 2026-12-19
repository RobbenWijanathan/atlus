"""Verify every saved real-only ANN and compute matched cross-city endpoints."""

import json
import numpy as np
import torch
from .p7_road import DEST, Network, SEEDS, build, batches, read, sha, Panel, decode
from .p7_evaluate import draws, old, bank_view


def capture(y, z):
    # Top 5%, fractional ties, rounded up by less than one road.
    k = int(np.ceil(len(z) * 0.05))
    boundary = np.partition(z, -k)[-k]
    fraction = (k - (z > boundary).sum()) / (z == boundary).sum()
    return float((y[z > boundary].sum() + fraction * y[z == boundary].sum()) / y.sum())


def measures(y, m, visits):
    def dev(a, b):
        return b - a + a * (np.log(a.clip(1e-12)) - np.log(b.clip(1e-12)))

    y, m = y.astype(float), m.astype(float)
    Y, M = y.sum(0), m.sum(0)
    whole = dev(Y, M)
    full = dev(y, m).sum(0)

    def divergence(q):
        return (y * (np.log(y.clip(1e-12) / Y.clip(1e-12)) - np.log(q))).sum(0)

    loc = divergence(m / M)
    np.testing.assert_allclose(full, whole + loc, atol=1e-8)
    baseline = (visits.astype(float) + 0.05)[:, None]
    flow = divergence(baseline / baseline.sum())
    result = dict(
        count=float(full.mean() / 2000),
        location=float(loc.mean() / 2000),
        total=float(whole.mean() / 2000),
        oracle_flow=float(flow.mean() / 2000),
        volume_mae=float(np.mean(abs(Y - M))),
    )
    hit = [[capture(y[:, t], m[:, t]), capture(y[:, t], visits)] for t in range(3) if Y[t] > 0]
    return result, hit


def predict(p, maps, f, k):
    parts, mean, sd = batches(p, maps, f, "cpu")
    with np.load(DEST / f"stats{f}.npz") as z:
        np.testing.assert_allclose(z["mean"], mean)
        np.testing.assert_allclose(z["sd"], sd)
    ids, b = parts[-1]
    runs = []
    stats = []
    for seed in SEEDS:
        task = f"{k}-{f}-{seed}"
        path = DEST / task
        h = read(path / "history.json")
        if (
            h["signature"][:2] != [sha(DEST / "lock.json"), task]
            or h["predictions"] != sha(path / "out.npz")
            or h["init"] != read(DEST / f"J0-{f}-{seed}" / "history.json")["init"]
        ):
            raise ValueError(task)
        ck = max(c for c in path.glob("*.pt") if c.stem.split("-")[-1] == sha(c))
        st = torch.load(ck, map_location="cpu", weights_only=True)["state"]
        if st["signature"] != h["signature"] or st["step"] != h["step"] or not st["done"]:
            raise ValueError("Incomplete fit")
        model = Network(len(mean))
        model.load_state_dict(st["best_weights"])
        model.eval()
        with torch.no_grad():
            out = model(b)
        with np.load(path / "out.npz") as z:
            np.testing.assert_array_equal(ids, z["ids"])
            for key, tensor in zip(("mass", "total", "raw", "risk"), out):
                np.testing.assert_allclose(z[key], tensor.numpy(), atol=1e-5, rtol=1e-4)
            runs.append({key: z[key] for key in ("raw", "risk", "mass")})
        stats.append([h["best"], h["step"], h["done"]])
    return (
        ids,
        b["owner"].numpy(),
        {key: np.mean([a[key] for a in runs], 0) for key in runs[0]},
        stats,
    )


def evaluate():
    torch.set_num_threads(2)
    p = Panel()
    maps = build(p)
    ids = np.flatnonzero(p.real)
    names = sorted(set(p.group[ids]))
    boot = draws(p, names)
    prior = old.references(p)["mean"][1][:, 1]
    bank_view(p, slice(2, None))
    out = {"models": {}, "gains": {}}
    for k in ("J0", "J"):
        by = {}
        collected = {}
        stats = []
        hits = {}
        raw = np.full((p.n, 4), np.nan)
        risk = np.zeros((p.n, 2))
        for f in (1, 2, 3):
            test, owner, z, s = predict(p, maps, f, k)
            stats.append(s)
            raw[test] = z["raw"]
            risk[test, 1] = z["risk"]
            for j, i in enumerate(test):
                x, flow, y = maps[i]
                collected[i], hits[i] = measures(y, z["mass"][owner == j], flow)
        assert set(collected) == set(ids)
        scores = np.zeros_like(p.y)
        scores[ids] = 100 * decode(raw[ids], p.b["B"][ids], p.profile[ids])
        by = old.groups(p, scores, True)
        report = dict(summary=old.aggregate(by), stopping=stats)
        for g in names:
            subset = [i for i in ids if p.group[i] == g]
            for label in collected[subset[0]]:
                by[g][label] = float(np.mean([collected[i][label] for i in subset]))
            loc = [np.mean(hits[i], 0) for i in subset if hits[i]]
            if loc:
                by[g]["capture"], by[g]["static_capture"] = np.mean(loc, 0).tolist()
        report["H"] = old.risks(p, ids, risk, np.c_[prior, prior], by, boot)["standstill"]
        # The model has no E probability head. Discard placeholder E scores.
        for g in by.values():
            del g["drop"]
        report["groups"] = by
        report["district_times"] = sum(map(len, hits.values()))
        report["diagnostics"] = {
            key: float(np.mean([v[key] for v in by.values() if key in v]))
            for key in (
                "count",
                "total",
                "location",
                "oracle_flow",
                "volume_mae",
                "capture",
                "static_capture",
            )
        }
        report["capture_cities"] = sum("capture" in v for v in by.values())
        out["models"][k] = report
        print(
            k,
            report["summary"],
            report["diagnostics"],
            report["H"]["brier"],
            report["H"]["tp"],
            report["H"]["fp"],
        )
    a, b = [out["models"][k]["groups"] for k in ("J0", "J")]
    for key in ["count", "location", "total", "service", "high", "completion", "standstill"]:
        out["gains"][key] = old.interval([a[g][key] - b[g][key] for g in names], boot)
    (DEST / "analysis.json").write_text(json.dumps(out, allow_nan=False, indent=2))
    print(out["gains"])


if __name__ == "__main__":
    evaluate()
