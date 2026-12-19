"""Run one eligible C1 milestone. Stop at its immutable snapshot even as SUMO continues."""

import argparse
import json
import time
from pathlib import Path
from .c1_graphs import ROOT, d, save
from .c1_adapter import BASE
from .c1_stage import stage
from .c1_watch import eligible, FREEZE, MILESTONES
from .c1_checkpoint import report


def choose(n, job):
    if (job / "PAUSE").exists():
        raise RuntimeError("ANN milestone paused before snapshot selection")
    file = job / "snapshot.json"
    if file.exists():
        pinned = json.loads(file.read_bytes())
        p = Path(pinned["snapshot"])
        if pinned["sha"] != d.sha(p / "manifest.json"):
            raise ValueError("Snapshot changed")
        return p
    while time.time() < FREEZE:
        from .c1_release import guard

        guard(n)
        if (job / "PAUSE").exists():
            raise RuntimeError("ANN milestone paused during eligibility wait")
        info = report()
        if eligible(info) >= n:
            info = report(True)
            if eligible(info) >= n:
                path = Path(info["snapshot"])
                save(file, dict(snapshot=str(path), sha=d.sha(path / "manifest.json")))
                return path
        print("Waiting on eligible drawings", info["paired_by_source"], flush=True)
        if (ROOT / "PAUSE").exists() or time.time() - (info["worker_heartbeat"] or 0) > 900:
            raise RuntimeError("SUMO supervisor paused or stale")
        time.sleep(60)
    raise TimeoutError("Freeze")


def check_parents(control, job, returned=None):
    from .c1_train import latest, torch

    for original, branch in [
        (Path(control["local"]), job / "C-71"),
        (Path(control["remote"]) / "returned" / "G-71", returned or job / "graph_initial"),
    ]:
        parent = torch.load(latest(original), map_location="cpu", weights_only=True)["lineage"]
        alt = torch.load(latest(branch), map_location="cpu", weights_only=True)["lineage"]
        if parent != alt:
            raise ValueError("Different starting checkpoint")


def verify(a, job):
    from .c1_train import Dataset, Network, evaluate as predict, latest, signature, torch, np

    torch.set_num_threads(2)
    settings = json.loads((Path(a["panel"]) / "panel.json").read_bytes())
    if "source_weights" in settings:
        from .c1_balance import Dataset
    if "anchor" in settings:
        from .c1_anchor import Dataset, Network
    data = Dataset(a["panel"])
    snapshot = Path(a["snapshot"])
    results = {"reference": json.loads((snapshot / "reference.json").read_bytes())["metrics"]}
    ref = np.load(snapshot / "reference.npz")["actual"]
    for k, path in (("C", Path(a["local"])), ("G", Path(a["remote"]) / "returned" / "G-71")):
        state = torch.load(latest(path), map_location="cpu", weights_only=True)
        h = json.loads((path / "history.json").read_bytes())
        if (
            not state["done"]
            or state["signature"] != signature(data.panel, k, 71) + [False]
            or h["signature"] != state["signature"]
            or h["selected"] != state["selected"]
            or h["predictions"] != d.sha(path / "predictions.npz")
        ):
            raise ValueError("Invalid fit receipt")
        model = Network(k)
        model.load_state_dict(state["weights"])
        t = time.monotonic()
        _, cpu = predict(model, data, "cpu")
        elapsed = time.monotonic() - t
        saved = np.load(path / "predictions.npz")["values"]
        np.testing.assert_array_equal(saved[:, :2], cpu[:, :2])
        np.testing.assert_allclose(saved[:, 2:] / 100, cpu[:, 2:] / 100, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(saved[np.isin(saved[:, 1], [0, 4]), 2:4], ref, atol=1e-5)
        results[k] = dict(
            h["metrics"],
            selected=h["selected"],
            epochs=state["epoch"],
            median_train_seconds=float(np.median([x["train_seconds"] for x in state["curve"]])),
            peak_bytes=max(x["peak"] for x in state["curve"]),
            cpu_validation_seconds=elapsed,
            max_replay_points=float(abs(saved - cpu).max()),
        )
    save(job / "comparison.json", results)
    print("Verified paired validation results", job, flush=True)


def run(n, job, balanced=False, **kwargs):
    if (job / "PAUSE").exists():
        raise RuntimeError("ANN milestone paused before setup")
    from .c1_experiment import launch

    launch(n, weighting="balanced" if balanced else "group", **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--milestone", type=int, choices=MILESTONES, default=200)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--track", choices=("promoted", "study"))
    parser.add_argument("--arm", choices=("mixed", "synthetic", "real", "all"), default="mixed")
    parser.add_argument("--models", default="GCNT")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    arms = ("real", "synthetic", "mixed") if args.arm == "all" else (args.arm,)
    study = args.balanced or args.seed != 71 or args.arm != "mixed" or args.milestone == 100
    run(
        args.milestone,
        BASE / f"fit-{args.milestone}",
        args.balanced,
        track=args.track or ("study" if study else "promoted"),
        arms=arms,
        kinds=tuple(dict.fromkeys(args.models)),
        seed=args.seed,
        prepare=args.prepare,
        local_only=args.local_only,
    )
