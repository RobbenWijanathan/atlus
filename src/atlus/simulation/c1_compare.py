"""Compare verified C1 checkpoints on matched endpoint cases and on the expanded panel."""

from collections import defaultdict
from pathlib import Path
import argparse
import json
import numpy as np
from .c1_sources import d, save


def read(path):
    return json.loads(path.read_bytes())


def load(job):
    a = read(job / "assignment.json")
    check = read(job / "comparison.json")
    panel = Path(a["panel"]) / "panel.json"
    if a["digest"] != d.sha(panel):
        raise ValueError("Panel changed")
    doc = read(panel)
    rows = doc["records"]
    cases = {}
    expected = []
    for i, r in enumerate(rows):
        if r["split"] != "validation":
            continue
        for level, _, y, c in r["targets"]:
            if level in (0, 4):
                key = (r["id"], level)
                if key in cases:
                    raise ValueError("Repeated endpoint")
                cases[key] = (r["group"], r["kind"], r["band"], y, c)
                expected.append((i, level))
    y = np.array([v[-2:] for v in cases.values()])
    errors = {}
    for k, path in (("C", Path(a["local"])), ("G", Path(a["remote"]) / "returned" / "G-71")):
        f = path / "predictions.npz"
        history = read(path / "history.json")
        if (
            history["predictions"] != d.sha(f)
            or history["signature"][:3] != [a["digest"], k, 71]
            or history["selected"] != check[k]["selected"]
            or not history["done"]
        ):
            raise ValueError("Unverified predictions")
        with np.load(f) as z:
            p = z["values"]
        p = p[np.isin(p[:, 1], [0, 4])]
        np.testing.assert_array_equal(p[:, :2], expected)
        np.testing.assert_allclose(p[:, 2:4], y, atol=1e-5)
        errors[k] = abs(p[:, 4:] - p[:, 2:4])
    with np.load(Path(a["snapshot"]) / "reference.npz") as ref:
        np.testing.assert_allclose(ref["actual"], y, atol=1e-5)
        errors["reference"] = abs(ref["predicted"] - ref["actual"])
    return doc, cases, errors


def slices(cases):
    buckets = defaultdict(list)
    for i, ((_, level), (group, kind, band, *_)) in enumerate(cases.items()):
        source = "synthetic" if kind == "synthetic" else "real"
        for tag in {
            "overall",
            source,
            kind,
            kind + "_band" + str(band),
            source + "_level" + str(level),
            kind + "_level" + str(level),
        }:
            buckets[tag].append((i, group))
    return buckets


def summarize(items, after, before=None):
    indices = defaultdict(list)
    for i, g in items:
        indices[g].append(i)

    def means(err):
        return np.array([err[indices[g]].mean(axis=0) for g in sorted(indices)])

    current = means(after)
    out = dict(
        groups=len(indices),
        rows=len(items),
        service=current[:, 0].mean().item(),
        completion=current[:, 1].mean().item(),
    )
    if before is not None:
        prev = means(before)
        delta = prev - current
        out.update(previous=prev.mean(axis=0).tolist(), gain=delta.mean(axis=0).tolist())
        if len(indices) >= 3:
            draws = np.random.default_rng(71).integers(len(indices), size=(10000, len(indices)))
            out["interval95"] = np.percentile(delta[draws].mean(1), [2.5, 97.5], axis=0).T.tolist()
    return out


def compare(previous, current, balanced=False):
    a, old, x = load(previous)
    b, new, y = load(current)
    if balanced:
        if (
            "source_weights" in a
            or "source_weights" not in b
            or a != {k: v for k, v in b.items() if k != "source_weights"}
        ):
            raise ValueError("Weight comparison requires identical panels")
        np.testing.assert_array_equal(x["reference"], y["reference"])
    if not old or any(new.get(k) != v for k, v in old.items()):
        raise ValueError("Missing, changed or reassigned validation case")
    index = {k: i for i, k in enumerate(new)}
    order = [index[k] for k in old]
    result = dict(
        previous=str(previous),
        current=str(current),
        balanced=balanced,
        units=["service points", "completion percentage points"],
        gain_definition="previous MAE minus current MAE, equal groups",
    )
    for k in y:
        result[k] = dict(
            matched={t: summarize(items, y[k][order], x[k]) for t, items in slices(old).items()},
            current={t: summarize(items, y[k]) for t, items in slices(new).items()},
        )
    save(current / ("weight_effect.json" if balanced else "learning_curve.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    result = compare(args.previous, args.current, args.balanced)
    for k in ("G", "C", "reference"):
        print(k, result[k]["matched"]["real"])
