"""Freeze the development estimators, outputs and numerical eligibility checks."""

from pathlib import Path
import json
import numpy as np
from .r4p6_data import ROOT, Panel, schedule, sha
from .phase6_score import GPU


def read(path):
    return json.loads(path.read_bytes())


def screen(domains):
    def value(domain, k, metric):
        return domains[domain]["results"][k]["summary"][metric]

    candidates = {}
    for domain, metric, threshold in [("real", "service", 0.5), ("synthetic", "edit", 0.1)]:
        tree = value(domain, "T", metric)
        eligible = {}
        for k in "NCG":
            estimate = value(domain, k, metric)
            gain = domains[domain]["gains"]["T" + k][metric]
            eligible[k] = dict(
                practical=tree - estimate >= max(threshold, 0.05 * tree),
                positive=gain["ci"][0] > 0,
                coverage=value("real", k, "n") >= 18,
                beats_references=all(
                    estimate < value(domain, b, metric) for b in ("mean", "static")
                ),
                completion=all(
                    value(d, k, "completion") <= value(d, "T", "completion") + 0.5 for d in domains
                ),
                tail=all(value(d, k, "p90") <= value(d, "T", "p90") + 1 for d in domains),
            )
        valid = [k for k, v in eligible.items() if all(v.values())]
        order = sorted(
            valid, key=lambda k: (value(domain, k, metric), value(domain, k, "completion"))
        )
        if len(order) > 1 and all(
            value(domain, order[0], m) == value(domain, order[1], m) for m in (metric, "completion")
        ):
            raise ValueError("Latency needed to break tie")
        candidates[metric] = dict(gates=eligible, development_candidate=order[0] if order else None)
    return candidates


def freeze():
    panel = Panel()
    lock = read(ROOT / "lock.json")
    for path, digest in lock.items():
        if sha(Path(path)) != digest:
            raise ValueError("Source drift " + path)
    status = read(GPU / "complete.json")
    if (
        status["phase"] != "complete"
        or status["archive"] != sha(ROOT / "training.zip")
        or status["finished"] != [f"{t}{k}{f}-{s}" for t, k, f, s in schedule("NCG")]
    ):
        raise ValueError("Incomplete GPU campaign")
    for path, digest in status["files"].items():
        if sha(GPU / path) != digest:
            raise ValueError(path)
    receipts = read(ROOT / "receipts.json")
    files = {}
    for tier, k, f, s in schedule("T") + schedule("NCG"):
        key = f"{tier}{k}{f}-{s}"
        folder = (ROOT / "fits" if k == "T" else GPU) / key
        history = folder / "history.json"
        hist = read(history)
        if (
            hist["signature"][:2] != [panel.signature, key]
            or sha(history) != receipts[key]["receipt"]
        ):
            raise ValueError(key)
        if not f and hist["best"] != int(
            np.median([receipts[f"B{k}{i}-71"]["best"] for i in (1, 2, 3)])
        ):
            raise ValueError("Refit schedule")
        if k == "D" and hist["best"] != receipts[f"BN{f}-71"]["best"]:
            raise ValueError("Diagnostic duration")
        if k == "T":
            for name, digest in hist["files"].items():
                if sha(folder / name) != digest:
                    raise ValueError("Tree receipt")
        if not f:
            paths = (
                [folder / "risk.cbm", folder / "tree.cbm"]
                if k == "T"
                else [
                    GPU / n
                    for n in status["files"]
                    if n.startswith(key + "/") and n.endswith(".pt")
                ]
            )
            if not paths:
                raise ValueError("Missing weights")
            for path in [history, *paths]:
                files[path.as_posix()] = sha(path)
    src = Path("src/atlus/simulation")
    for path in (
        [
            ROOT / n
            for n in [
                "lock.json",
                "receipts.json",
                "slices.json",
                "spatial.json",
                "assessment-TNCGD.json",
            ]
        ]
        + [GPU / "complete.json"]
        + [
            src / (n + ".py")
            for n in (
                "phase6_evaluate",
                "phase6_validate",
                "phase6_slices",
                "phase6_spatial",
                "phase6_freeze",
                "phase6_watch",
                "phase5_evaluate",
                "r4b_features",
                "r4p5_features",
                "graph_v2",
                "r4_infrastructure",
                "r4_3c_controls",
            )
        ]
    ):
        files[path.as_posix()] = sha(path)
    assessment = read(ROOT / "assessment-TNCGD.json")
    if assessment["signature"] != panel.signature:
        raise ValueError("Assessment panel")
    gates = screen(assessment["domains"])
    result = dict(
        panel=panel.signature,
        archive=status["archive"],
        device=status["device"],
        torch=status["torch"],
        numpy=status["numpy"],
        seeds=[71, 173],
        files=files,
        gates=gates,
        elapsed_seconds=status["updated"] - status["started"],
        reserve_evaluated=False,
    )
    path = ROOT / "development_freeze.json"
    if path.exists() and read(path) != result:
        raise ValueError("Freeze drift")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    tmp.replace(path)
    print(
        sha(path),
        result["elapsed_seconds"],
        {k: v["development_candidate"] for k, v in gates.items()},
    )


if __name__ == "__main__":
    freeze()
