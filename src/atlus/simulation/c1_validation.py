"""Replay the common study on complete validation footprints and paired road edits."""

from collections import defaultdict, Counter
import hashlib
import json
import time
import numpy as np
from .c1_interventions import (
    OUT,
    read,
    child,
    panel,
    read_graph,
    paths,
    sim,
    save,
    d,
    lock_id,
    Path,
)
from .c1_compare import summarize
from .c1_checkpoint import verify_record
from .c1_release import location, check_task
from .c1_evaluation import verified, report
from .c1_protocol import ARMS
from .c1_score import Scorer, export, prepare, torch

MODELS = {a + "-" + k: location(200, "study", "group", a, k, 71) for a in ARMS for k in "NCGT"}


def models():
    torch.set_num_threads(2)
    ref = None
    out = {}
    for tag, path in MODELS.items():
        task = check_task(path)
        m = verified(path)["model"]
        if (
            task["arm"] + "-" + task["kind"] != tag
            or task["seed"] != 71
            or (ref is not None and task["evaluation_sha"] != ref)
        ):
            raise ValueError("Unmatched model")
        ref = task["evaluation_sha"]
        scorer = Scorer(export(path))
        bank = np.load(path / "assessment.npz")["values"]
        out[tag] = (scorer, bank, m["sha"])
    return out


def exposures(r, meta, lock, edit=None):
    vals = np.empty((2, 2, 2))
    receipt = []
    for i in range(4):
        a = verify_record(r, meta, i, lock, True)
        if not a:
            raise ValueError("Incomplete parent")
        if edit:
            kid = r["id"] + "-" + edit
            status = read(OUT / r["id"] / (edit + ".json"))
            if status["row"] != dict(r, id=kid):
                raise ValueError("Edited workload changed")
            filename = OUT / "labels" / kid / f"{i}.zip"
            spec = dict(sim.trial(status["row"], i), lock=lock, graph=status["graph"])
            trial = sim.load(filename, spec)
            b = read(filename.with_suffix(".json"))
            if (
                dict(trial, sha=d.sha(filename)) != b
                or b["warnings"]
                or b["audit"]["arc_count"] != status["arcs"]
                or any(
                    a[k] != b[k]
                    for k in (
                        "level",
                        "repeat",
                        "offered",
                        "seed",
                        "pattern",
                        "policy",
                        "cut",
                        "end",
                        "arguments",
                    )
                )
            ):
                raise ValueError("Corrupt child archive or unmatched exposure")
            a = b
        if not 0 <= a["points"] <= a["completion"] <= 100:
            raise ValueError("Unphysical outcome")
        vals[a["level"] // 4, a["repeat"]] = a["points"], a["completion"]
        receipt.append(a["sha"])
    return vals, receipt


def predict(models, g, domain, r):
    x, f, base = prepare(g, domain, r["pattern"], [r["loads"][j] for j in (0, 4)])
    pred = {key: m.predict_prepared(x, f, base).tolist() for key, (m, _, _) in models.items()}
    pred["routing"] = np.repeat(100 * base.numpy(), 2, axis=0).tolist()
    return pred


def record(r, op, models, idx, lock):
    k = r["id"]
    if r["split"] != "validation" or r["policy"] != "PFA":
        raise ValueError("Not a C1 validation drawing")
    meta = read(paths(r)[0])
    y, archive = exposures(r, meta, lock, op)
    folder = OUT / "scored"
    folder.mkdir(exist_ok=True)
    file = folder / (k + "-" + (op or "parent") + ".json")
    digest = d.sha(Path(__file__))
    code = d.sha(Path(__file__).with_name("c1_score.py"))
    spec = dict(
        archive=archive,
        code=code,
        validator=digest,
        lock=lock,
        models={key: sha for key, (_, _, sha) in models.items()},
    )
    if file.exists() and read(file)["spec"] == spec:
        return read(file)
    g, domain = read_graph(r, meta)
    if op:
        g = child(g, read(OUT / k / "plan.json"), op)
        if g.digest != read(OUT / k / (op + ".json"))["graph"]:
            raise ValueError("Edited graph changed")
    t = time.monotonic()
    pred = predict(models, g, domain, r)
    replay = {}
    if not op and k in idx:
        for key, (_, bank, _) in models.items():
            valid = bank[(bank[:, 0] == idx[k]) & np.isin(bank[:, 1], [0, 4])]
            np.testing.assert_array_equal(valid[:, 1], [0, 4])
            np.testing.assert_allclose(valid[:, 2:4], y.mean(1), atol=0.00001)
            np.testing.assert_allclose(valid[:, 4:], pred[key], atol=0.001, rtol=0)
            replay[key] = float(abs(valid[:, 4:] - pred[key]).max())
    result = dict(
        spec=spec,
        pred=pred,
        truth=y.tolist(),
        replay=replay,
        graph=g.digest,
        seconds=time.monotonic() - t,
    )
    save(file, result)
    print(k, op or "parent", round(result["seconds"], 2), flush=True)
    return result


def matched(parent, edited):
    if parent["graph"] == edited["graph"] or parent["pred"].keys() != edited["pred"].keys():
        raise ValueError("Invalid intervention")
    effect = np.subtract(edited["truth"], parent["truth"])
    delta = {key: np.subtract(edited["pred"][key], val) for key, val in parent["pred"].items()}
    delta["no_change"] = np.zeros((2, 2))
    return effect, delta


def summarize_edits(items):
    # Each row is one city, edit and load with two matched repeats.
    if not items:
        return {}
    truth = np.asarray([v[1] for v in items])
    avg = truth.mean(1)
    clear = (np.abs(avg[:, 0]) >= 2) & (np.sign(truth[:, 0, 0]) == np.sign(truth[:, 1, 0]))
    idx = [(j, e[0]) for j, e in enumerate(items)]
    metrics = {}
    for key in items[0][2]:
        pred = np.asarray([v[2][key] for v in items])
        success = (np.sign(pred[:, 0]) == np.sign(avg[:, 0])) & clear
        metrics[key] = dict(
            summarize(idx, abs(pred - avg), abs(avg)),
            right=int(success.sum()),
            qualifying=int(clear.sum()),
            mean_abs_predicted_delta=float(abs(pred[:, 0]).mean()),
        )
    return dict(
        metrics=metrics,
        opposite_repeat_signs=int((truth[:, 0, 0] * truth[:, 1, 0] < 0).sum()),
        mean_repeat_gap=float(abs(truth[:, 0, 0] - truth[:, 1, 0]).mean()),
    )


def evaluate():
    cohort = read(OUT / "cohort.json")
    if cohort["lock"] != lock_id() or cohort["code"] != d.sha(
        Path(__file__).with_name("c1_interventions.py")
    ):
        raise ValueError("Edit recipe changed")
    idx = {r["id"]: i for i, r in enumerate(panel()) if r["split"] == "validation"}
    candidates = cohort["rows"]
    if len({r["group"] for r in candidates if r["kind"] == "crop"}) != 12:
        raise ValueError("Cohort mismatch")
    models_by_key = models()
    progress = read(OUT / "status.json") if (OUT / "status.json").exists() else {}
    by_edit = defaultdict(list)
    detailed = {}
    whole = {}
    full_groups = defaultdict(list)
    replay = []
    for r in sorted(candidates, key=lambda r: r["kind"] != "full"):
        k = r["id"]
        parent = record(r, None, models_by_key, idx, cohort["lock"])
        replay.extend(parent["replay"].values())
        if r["kind"] == "full":
            y = np.asarray(parent["truth"])
            actual = y.mean(1)
            group = "frozen" if k in idx else "later"
            whole[k] = dict(
                group=group,
                pattern=r["pattern"],
                truth=actual.tolist(),
                repeat_gap=abs(y[:, 0] - y[:, 1]).tolist(),
                predictions=parent["pred"],
            )
            for tag in (group, "all"):
                full_groups[tag].append(
                    {name: abs(np.subtract(pred, actual)) for name, pred in parent["pred"].items()}
                )
        for op in ("close", "add"):
            key = k + "-" + op
            if progress.get(key) != "complete":
                continue
            edited = record(r, op, models_by_key, idx, cohort["lock"])
            effect, delta = matched(parent, edited)
            detailed[key] = dict(
                truth=effect.tolist(), pred={a: b.tolist() for a, b in delta.items()}
            )
            for j, level in enumerate(("low", "high")):
                row = r["group"], effect[j], {a: b[j] for a, b in delta.items()}
                for tag in (
                    r["kind"],
                    r["kind"] + "_" + op,
                    r["kind"] + "_" + level,
                    r["kind"] + "_" + op + "_" + level,
                ):
                    by_edit[tag].append(row)
    summaries = {}
    for tag, rows in full_groups.items():
        summaries[tag] = {
            key: np.mean([r[key] for r in rows], axis=(0, 1)).tolist() for key in rows[0]
        }
    out = dict(
        created=time.time(),
        progress=progress,
        planned=2 * len(candidates),
        matched=len(detailed),
        max_replay=max(replay),
        whole=whole,
        whole_mae=summaries,
        edits={tag: summarize_edits(rows) for tag, rows in by_edit.items()},
        details=detailed,
    )
    save(OUT / "validation.json", out)
    print("Verified", len(whole), "footprints and", len(detailed), "edits", flush=True)


if __name__ == "__main__":
    evaluate()
