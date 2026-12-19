"""Source-transfer diagnostics at one frozen milestone. Development validation only."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from .c1_watch import arrays, group_mean
from .c1_sources import save, d

ARMS = ("real", "synthetic", "mixed")


def source(k):
    return "synthetic" if k == "synthetic" else "real"


def report(meta, errors):
    out = {}
    for target in ("real", "synthetic", "crop", "full"):
        idx = [i for i, k in enumerate(meta) if target in (source(k[1]), k[1])]
        if not idx:
            continue
        groups = defaultdict(list)
        for i in idx:
            groups[meta[i][0]].append(errors[i])
        means = np.array([np.mean(v, axis=0) for v in groups.values()])
        out[target] = dict(
            drawings=len(idx) // 2,
            groups=len(groups),
            service=float(means[:, 0].mean()),
            completion=float(means[:, 1].mean()),
        )
    return out


def paired(meta, errors):
    gains = {}
    for target in ARMS[:2]:
        for a in ARMS[:2]:
            diff = defaultdict(list)
            for i, k in enumerate(meta):
                if source(k[1]) == target:
                    diff[k[0]].append(errors[a][i, 0] - errors["mixed"][i, 0])
            v = np.array([np.mean(x) for x in diff.values()])
            draws = np.random.default_rng(7100).choice(v, (10000, len(v))).mean(1)
            gains[a + "_to_mixed_on_" + target] = dict(
                gain=float(v.mean()), interval=np.percentile(draws, [2.5, 97.5]).tolist()
            )
    return gains


def reference(folder, dest):
    from catboost import CatBoostRegressor

    manifest = json.loads((folder / "manifest.json").read_bytes())
    for f, h in manifest["files"].items():
        if d.sha(folder / f) != h:
            raise ValueError("Snapshot hash")
    x, y, train = arrays(folder, "train")
    u, v, valid = arrays(folder, "validation")
    if {k[0] for k in train} & {k[0] for k in valid}:
        raise ValueError("Group leak")
    reference = np.load(folder / "reference.npz")
    np.testing.assert_array_equal(v, reference["actual"])

    def fit(idx):
        counts = Counter(train[i][0] for i in idx)
        weights = np.array([1 / counts[train[i][0]] for i in idx])
        model = CatBoostRegressor(
            loss_function="MultiRMSE",
            iterations=200,
            depth=5,
            learning_rate=0.05,
            random_seed=71,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x[idx], y[idx], sample_weight=weights / weights.mean())
        return abs(model.predict(u, thread_count=2) - v)

    selections = {a: [i for i, k in enumerate(train) if source(k[1]) == a] for a in ARMS[:2]}
    errors = {k: fit(idx) for k, idx in selections.items()}
    errors["mixed"] = abs(reference["predicted"] - v)
    # Same number of drawings and request conditions, sampled in paired loads.
    # The control still has different numbers of independent groups and different scale mixes.
    for idx in selections.values():
        if any(
            train[i][:3] != train[i + 1][:3] or train[i][3] != "0" or train[i + 1][3] != "4"
            for i in idx[::2]
        ):
            raise ValueError("Unpaired endpoints")
    half = min(map(len, selections.values())) // 4
    controls = []
    rng = np.random.default_rng(10371)
    for rep in range(8):
        real, synth = [
            rng.permutation(np.array(idx).reshape(-1, 2))[: 2 * half] for idx in selections.values()
        ]
        mixed = np.vstack([real[:half], synth[:half]])
        controls.append(
            {
                k: report(valid, fit(sorted(idx.flatten())))
                for k, idx in zip(ARMS, (real, synth, mixed))
            }
        )
    result = dict(
        snapshot=d.sha(folder / "manifest.json"),
        training={
            k: dict(drawings=len(idx) // 2, groups=len({train[i][0] for i in idx}))
            for k, idx in selections.items()
        },
        full={k: report(valid, v) for k, v in errors.items()},
        paired=paired(valid, errors),
        equal_drawings=2 * half,
        controls=controls,
    )
    save(dest, result)
    print(result["full"], result["paired"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    job = parser.parse_args().job
    reference(
        Path(json.loads((job / "assignment.json").read_bytes())["snapshot"]),
        job / "source_reference.json",
    )
