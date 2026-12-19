"""Single frozen synthetic reserve comparison, with base-level uncertainty."""

from collections import defaultdict
import json
import numpy as np
from .phase6c_run import OUT, read, sha, verify, freeze, require, pins, index, SIDES, Path
from .phase6_score import Scorer, decode, raw_prediction

MODELS = ("BT", "BG", "static", "zero")


def summarize(truth, est):
    y = np.array(truth, dtype=float)
    require(y.ndim == 2 and y.shape[1] == 2 and len(y) in (2, 4), "Paired changes")
    delta = y.mean(0)
    eligible = abs(delta[0]) >= 0.5 and (np.all(y[:, 0] > 0) or np.all(y[:, 0] < 0))
    decision = abs(est) > 0.5
    return dict(
        error=abs(est - delta[0]),
        bias=est - delta[0],
        eligible=float(eligible),
        eligible_decided=float(eligible and decision),
        eligible_right=float(eligible and decision and est * delta[0] > 0),
        abstain=float(not decision),
        opposite=float(est * delta[0] < 0),
        false_gain=float(est > 0.5 and delta[0] <= 0),
        decline=float(delta[1] < -2),
        recommended_decline=float(est > 0.5 and delta[1] < -2),
        regret=max(0.0, delta[0]) - delta[0] * (est > 0.5),
    )


def statistics(data, draws):
    data = np.asarray(data)
    return dict(
        value=float(data.mean()), ci=np.percentile(data[draws].mean(1), [2.5, 97.5]).tolist()
    )


def ratio(a, b, draws):
    v = a[draws].sum(1)
    d = b[draws].sum(1)
    keep = d > 0
    return dict(
        value=float(a.sum() / b.sum()) if b.sum() else None,
        ci=np.percentile(v[keep] / d[keep], [2.5, 97.5]).tolist() if keep.any() else None,
        undefined=int(sum(~keep)),
    )


def compare(rows):
    bases = sorted({x["base"] for x in rows})
    draws = np.random.default_rng(61071).integers(len(bases), size=(10000, len(bases)))
    summaries = {}
    errors = {}
    for model in MODELS:
        names = rows[0]["metrics"][model].keys()

        def values(key):
            return np.array(
                [np.mean([r["metrics"][model][key] for r in rows if r["base"] == b]) for b in bases]
            )

        arr = {key: values(key) for key in names}
        errors[model] = arr["error"]
        item = summaries[model] = {k: statistics(v, draws) for k, v in arr.items()}
        item["counts"] = {
            k: int(sum(r["metrics"][model][k] for r in rows))
            for k in names
            if k not in ("error", "bias", "regret", "service", "completion")
        }
        for k, a, b in [
            ("coverage", "eligible_decided", "eligible"),
            ("accuracy", "eligible_right", "eligible_decided"),
            ("all_eligible_accuracy", "eligible_right", "eligible"),
        ]:
            item[k] = ratio(arr[a], arr[b], draws)
        if model in ("BT", "BG"):
            item["p90"] = float(np.percentile(arr["service"], 90))
        item["by_load"] = {
            load: float(
                np.mean(
                    [
                        np.mean(
                            [
                                r["metrics"][model]["error"]
                                for r in rows
                                if r["base"] == b and r["load"] == load
                            ]
                        )
                        for b in bases
                    ]
                )
            )
            for load in (125, 2000)
        }
    gains = {}
    for name in ("BT", "static", "zero"):
        diff = errors[name] - errors["BG"]
        leave = (diff.sum() - diff) / (len(diff) - 1)
        gains[name] = dict(
            **statistics(diff, draws), leave=[float(leave.min()), float(leave.max())]
        )
    g, t = summaries["BG"], summaries["BT"]
    criteria = dict(
        positive=gains["BT"]["ci"][0] > 0,
        margin=gains["BT"]["value"] >= max(0.1, 0.05 * t["error"]["value"]),
        references=min(gains[k]["value"] for k in ("static", "zero")) > 0,
        completion=g["completion"]["value"] <= t["completion"]["value"] + 0.5,
        tail=g["p90"] <= t["p90"] + 1,
    )
    return dict(
        n=len(bases),
        cases=len(rows),
        models=summaries,
        gains=gains,
        gates=criteria,
        superiority=all(criteria.values()),
        rows=rows,
    )


def predictions(groups):
    # The lock fixes service predictions. Reproduce them exactly before adding
    # the prespecified completion guardrail from the very same raw readout.
    import torch

    torch.set_num_threads(2)
    models = {k: Scorer(k) for k in ("BT", "BG")}
    pred = read(OUT / "predictions.json")
    completion = {}
    for group in groups:
        for side in SIDES:
            path = OUT / "maps" / f"{group}-{side}.npz"
            locked = pred[group][side]
            require(sha(path) == locked["map"], "Map digest")
            with np.load(path) as z:
                a = dict(z)
            x = a["common"][None]
            for k, scorer in models.items():
                result = np.mean([raw_prediction(m, k, x, a) for m in scorer.models], axis=0)
                both = 100 * decode(result[:, :4], x[:, [0, 2]], np.ones(1))[0]
                np.testing.assert_allclose(both[:, 0], locked[k], atol=1e-6, rtol=0)
                completion[group, side, k] = both[:, 1]
    return {
        g: {
            s: {k: np.column_stack([pred[g][s][k], completion[g, s, k]]).tolist() for k in models}
            for s in SIDES
        }
        for g in groups
    }


def check():
    verify()
    pins()
    for path, h in read(OUT / "run_lock.json").items():
        require(sha(Path(path)) == h, "Replay drift")
    return read(OUT / "manifest.json")["groups"]


def prepare():
    groups = check()
    freeze(OUT / "guardrails.json", predictions(groups))
    freeze(
        OUT / "comparison_lock.json",
        {
            str(p): sha(p)
            for p in (
                OUT / "guardrails.json",
                OUT / "run_lock.json",
                OUT / "predictions.json",
                Path(__file__),
            )
        },
    )
    print("Guardrail lock", sha(OUT / "comparison_lock.json"))


def evaluate():
    groups = check()
    for path, h in read(OUT / "comparison_lock.json").items():
        require(sha(Path(path)) == h, "Comparison drift")
    require(len(groups) == 76 and len({r["base"] for r in groups.values()}) == 58, "Incomplete")
    require(read(OUT / "errors.json") == [], "Failed runs")
    bank = index(read(OUT / "verified.json"), groups)
    static = read(OUT / "predictions.json")
    predictions = read(OUT / "guardrails.json")

    def get(key):
        e = bank[key]
        path = OUT / "banks" / (e["key"] + ".zip")
        require(sha(path) == e["sha"], "Drift after verification")
        import zipfile

        with zipfile.ZipFile(path) as z:
            a = json.loads(z.read("score.json"))
        return [a["points"], a["completion"]]

    rows = []
    for g, r in groups.items():
        for i, load in enumerate([125, 2000]):
            y = np.array([[get((g, side, load, s)) for s in r["parent"]["2000"]] for side in SIDES])
            changes = y[1] - y[0]
            result = {}
            for k in MODELS:
                if k == "zero":
                    change = 0.0
                elif k == "static":
                    change = static[g]["child"][k][i] - static[g]["parent"][k][i]
                else:
                    pred = np.array([predictions[g][s][k][i] for s in SIDES])
                    change = pred[1, 0] - pred[0, 0]
                result[k] = summarize(changes, change)
                if k in ("BT", "BG"):
                    service, completion = np.abs(pred - y.mean(1)).mean(0)
                    result[k].update(service=service, completion=completion)
            rows.append(
                dict(group=g, base=r["base"], load=load, truth=changes.tolist(), metrics=result)
            )
    stats = compare(rows)
    stats.update(
        comparison=sha(OUT / "comparison_lock.json"), verification=sha(OUT / "verified.json")
    )
    freeze(OUT / "confirmation.json", stats)
    print("Complete", stats["gates"], stats["gains"], sha(OUT / "confirmation.json"))


if __name__ == "__main__":
    import sys

    {"prepare": prepare, "evaluate": evaluate}[sys.argv[1]]()
