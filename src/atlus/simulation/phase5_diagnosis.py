"""Group-level exploratory statistics. No reserved labels or parameter fitting."""

from collections import defaultdict
import json
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from .r4p5_data import ROOT, Panel, sha
from .phase5_transfer import check_inputs


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def comparison(groups):
    """Equal weight per base or city, independent resampling between domains."""
    rng = np.random.default_rng(55071)
    out, draws = {}, []
    for domain in ("synthetic", "real"):
        values = groups[domain]
        matrix = np.stack([np.mean(rows, 0) for rows in values.values()])
        out[domain] = dict(n=len(values), mean=matrix.mean(0).tolist())
        indices = rng.integers(len(matrix), size=(10000, len(matrix)))
        draws.append(matrix[indices].mean(1))
    out["difference"] = np.subtract(out["real"]["mean"], out["synthetic"]["mean"]).tolist()
    out["intervals"] = np.percentile(draws[1] - draws[0], [2.5, 97.5], axis=0).T.tolist()
    return out


def gap(p, data, dev):
    out = {}
    for w in (2.5, 5.0):
        for j, load in enumerate((125, 2000)):
            groups = defaultdict(lambda: defaultdict(list))
            for key, banks in data.items():
                i = int(key)
                row = p.rows[i]
                if row["width"] != w:
                    continue
                domain = "real" if row["real"] else "synthetic"
                static = p.x["B"][i, 0] * 100.0
                truth = p.y[i, j, 0] * 100
                proxy, failure, moving, waiting = np.mean(
                    [[x[k] for k in ("proxy", "failure", "moving", "waiting")] for x in banks[j]], 0
                )
                np.testing.assert_allclose(proxy - truth, failure + moving + waiting, atol=1e-6)
                stats = dict(
                    probe_error=static - proxy,
                    failure=failure,
                    moving=moving,
                    waiting=waiting,
                    loss=static - truth,
                )
                for model in ("BT", "BN", "BC", "BG"):
                    pred = dev[domain]["summary"][model]["cases"][key][j][0]
                    stats[model + "_correction"] = static - pred
                    stats[model + "_bias"] = pred - truth
                groups[domain][row["group"]].append(list(stats.values()))
            out[f"{w}/{load}"] = dict(metrics=list(stats), **comparison(groups))
    return out


def junctions(p):
    speed = (
        read("junction_speed")
        if (ROOT / "junction_speed.json").exists()
        else read("junction_intervention")
    )
    length = read("junction_length")
    groups = defaultdict(lambda: defaultdict(list))
    for a, b in zip(length, speed, strict=True):
        if (a["profile"], a["seed"]) != (b["profile"], b["seed"]) or a["warnings"] or b["warnings"]:
            raise ValueError("Invalid pairing")
        if a["max_error"] > 0.001:
            raise ValueError("Length reconciliation failed")
        i = int(a["profile"])
        groups["real" if p.real[i] else "synthetic"][p.group[i]].append(
            [a["excess"], a["length_loss"], a["gain"], b["gain"]]
        )
    return dict(
        metrics=[
            "distance_ratio_minus_one",
            "static_length_loss",
            "half_length_gain",
            "turn_speed_gain",
        ],
        count=sum(r["count"] for r in length),
        max_error=max(r["max_error"] for r in length),
        **comparison(groups),
    )


def severe(p, dev):
    out = {}
    for f in range(4):
        fit, _, test = p.split(f)

        def event(ids):
            return p.profile[ids] & ((p.y[ids, 0, 1] - p.y[ids, 1, 1]) >= 0.1)

        out[f] = dict(
            positives=int(event(fit).sum()),
            assess=int(event(test).sum()),
            training_weight=float(p.weights(fit, True)[event(fit)].sum()),
        )
    for key in ("BT", "BN", "BC", "BG"):
        cases = dev["synthetic"]["summary"][key]["cases"]
        ids = np.array([int(i) for i in cases])
        truth = p.y[ids] * 100
        pred = np.array(list(cases.values()))
        drop = truth[:, 0, 1] - truth[:, 1, 1]
        score = pred[:, 0, 1] - pred[:, 1, 1]
        target = drop >= 10
        err = abs(pred[:, 1, 0] - truth[:, 1, 0])
        out[key] = dict(
            event_drop=float(drop[target].mean()),
            predicted=float(score[target].mean()),
            max_predicted=float(score[target].max()),
            event_error=float(err[target].mean()),
            other_error=float(err[~target].mean()),
        )
        for limit in (5, 20):
            keep = np.array([p.rows[i]["width"] <= limit for i in ids])
            out[key][limit] = dict(
                n=int(keep.sum()),
                auc=float(roc_auc_score(target[keep], score[keep])),
                ap=float(average_precision_score(target[keep], score[keep])),
            )
    return out


def radii(results):
    out = {}
    for k in sorted({x["profile"] for x in results}):
        sub = [x for x in results if x["profile"] == k]

        def delta(field):
            values = [[x[field] for x in sub if x["load"] == n] for n in (125, 2000)]
            if list(map(len, values)) != [2, 2]:
                raise ValueError("Unmatched radii")
            return float(np.subtract(*values).mean())

        out[k] = [delta("baseline"), delta("alternative")]
    return out


def main():
    p = Panel()
    check_inputs(p)
    dev = read("comparison")
    if dev["signature"] != p.signature:
        raise ValueError("Stale evaluation")
    out = dict(
        gap=gap(p, read("mechanisms"), dev),
        junctions=junctions(p),
        collapse=severe(p, dev),
        radius=radii(read("radius_replay")),
    )
    target = ROOT / "diagnosis.json"
    target.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(sha(target))


if __name__ == "__main__":
    main()
