"""Compile a portable, train-only panel and check all locked reference contrasts."""

import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np

ROOT = Path("dataset/outputs/r4b")
SIDES = ("parent", "child")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def change(a, b):
    values = []
    for x, y in ((a, b), (b, a)):
        remaining = Counter(y["codes"])
        keep = []
        for i, key in enumerate(x["codes"]):
            if remaining[key]:
                remaining[key] -= 1
            else:
                keep.append(i)
        arc = x["arc"][keep]
        values.append(np.r_[len(arc), arc.sum(0), arc.max(0, initial=0)])
    return np.r_[
        values[0] + values[1], abs(values[0] - values[1]), np.mean(abs(a["utility"] - b["utility"]))
    ]


def targets(p, labels, local):
    n = int(p["offered"])
    y = []
    for side in SIDES:
        r = labels[p[side]]
        y.append(
            [
                float(r["points"]) / 100,
                float(r["vehicle_points"]) / 100,
                float(r["arrived"]) / n,
                float(r["backlog_share"]),
            ]
        )
    y = np.array(y)
    c = sorted(local, key=lambda r: int(r["cell"]))
    if [int(r["cell"]) for r in c] != list(range(16)):
        raise ValueError("Cell coverage")
    counts = np.array([int(r["count"]) for r in c])
    totals = np.array([[float(r[k + "_sum"]) / 100 for r in c] for k in (*SIDES, "gain", "harm")])
    gross = (float(p["gain"]) + float(p["harm"])) / 100
    if (
        counts.sum() != n * int(p["banks"])
        or not np.allclose(
            totals.sum(1) / counts.sum(),
            [*y[:, 0], float(p["gain"]) / 100, float(p["harm"]) / 100],
            atol=1e-9,
            rtol=0,
        )
        or not np.allclose(totals[1] - totals[0], totals[2] - totals[3], atol=1e-8)
        or abs(y[1, 0] - y[0, 0] - float(p["delta"]) / 100) > 1e-8
        or np.any(np.diff(y[:, :3]) < -1e-8)
    ):
        raise ValueError("Broken paired labels")
    return y, totals[:2] / np.maximum(counts, 1), counts / counts.sum(), gross


def compile_panel():
    from .r4b_features import verify, BUNDLE, REPORT, rows, LOCK, validate_input

    verify()
    with zipfile.ZipFile(BUNDLE) as z:
        labels = {r["key"]: r for r in rows(z, "labels")}
        meta = {r["key"]: r for r in rows(z, "inputs")}
        local = defaultdict(list)
        for r in rows(z, "local"):
            local[r["pair"]].append(r)
        pairs = rows(z, "pairs")
    roles = [
        {
            r["base"]: r["role"]
            for r in csv.DictReader((REPORT / "r4_phase4_folds.csv").read_text().splitlines())
            if int(r["fold"]) == fold
        }
        for fold in range(1, 4)
    ]
    freq = Counter(p["base"] for p in pairs)
    if len(freq) != 178 or len(pairs) != 757 or set(labels) != set(meta) or len(meta) != 1514:
        raise ValueError("Training panel")
    features, outcomes, hashes = [], [], {}
    for f in meta.values():
        validate_input(f)
    version = json.loads((ROOT / "compiler.json").read_text())
    if version != dict(bundle=LOCK, source=digest(Path(__file__).with_name("r4b_features.py"))):
        raise ValueError("Stale features")
    hashes["compiler.json"] = digest(ROOT / "compiler.json")
    for p in pairs:
        if p["split"] != "train" or abs(float(p["weight"]) * freq[p["base"]] * 178 - 1) > 1e-9:
            raise ValueError("Invalid weight or split")
        x = []
        for side in SIDES:
            f = meta[p[side]]
            if any(f[k] != meta[p["parent"]][k] for k in ("km", "radius", "offered", "workload")):
                raise ValueError("Mismatched scenario")
            file = ROOT / "features" / (p[side] + ".npz")
            hashes[str(file.relative_to(ROOT).as_posix())] = digest(file)
            with np.load(file) as z:
                x.append(
                    {
                        k: z[k]
                        for k in (
                            "common",
                            "local",
                            "utility",
                            "codes",
                            "arc",
                            "nodes",
                            "origin",
                            "od",
                            "pi",
                        )
                    }
                )
        if any(not np.array_equal(x[0][k], x[1][k]) for k in ("origin", "od", "pi")):
            raise ValueError("Probe mismatch")
        features.append(([r["common"] for r in x], [r["local"] for r in x], change(*x)))
        outcomes.append(targets(p, labels, local[p["pair"]]))
        p.update(km=f["km"], nodes=int(x[0]["nodes"]), roles=[r[p["base"]] for r in roles])
    for name, keys, data in [
        ("inputs", "common local change", features),
        ("targets", "y cell weights gross", outcomes),
    ]:
        np.savez(ROOT / (name + ".npz"), **dict(zip(keys.split(), map(np.array, zip(*data)))))
    (ROOT / "pairs.json").write_text(json.dumps(pairs))
    diagnostic = np.array(
        [
            [
                [float(labels[p[k]][field] or "nan") for field in ("access", "finish_given_route")]
                for k in SIDES
            ]
            for p in pairs
        ]
    )
    np.save(ROOT / "diagnostic.npy", diagnostic)
    for file in ("pairs.json", "inputs.npz", "targets.npz", "diagnostic.npy"):
        hashes[file] = digest(ROOT / file)
    panel = Panel(check=False)
    refs = []
    for r in csv.DictReader((REPORT / "r4_phase4_contrasts.csv").read_text().splitlines()):
        ids = [
            i
            for i, p in enumerate(pairs)
            if panel.standard[i]
            and p["offered"] == r["offered"]
            and (r["cohort"] == "common" or p["phase"] == "3f")
        ]
        e = panel.common[ids, :, 0] - panel.y[ids, :, 0]
        errors = np.c_[abs(panel.delta[ids]), abs(e[:, 1] - e[:, 0]), abs(e).mean(1)]
        result = panel.average(ids, errors) * 100
        if not np.allclose(
            result, [float(r[k]) for k in ("zero", "static", "absolute")], atol=1e-6, rtol=0
        ):
            raise ValueError((result, r))
        refs.append(result.tolist())
    (ROOT / "manifest.json").write_text(
        json.dumps(dict(bundle=LOCK, files=hashes, refs=refs), sort_keys=True)
    )
    print(refs)


class Panel:
    def __init__(self, root=ROOT, check=True):
        self.root = Path(root)
        if check:
            manifest = json.loads((self.root / "manifest.json").read_text())
            for k, v in manifest["files"].items():
                if digest(self.root / k) != v:
                    raise ValueError("Corrupt file " + k)
        self.pairs = json.loads((self.root / "pairs.json").read_text())
        self.diagnostic = np.load(self.root / "diagnostic.npy")
        for name in ("inputs", "targets"):
            with np.load(self.root / (name + ".npz")) as z:
                for k in z.files:
                    if not np.isfinite(z[k]).all():
                        raise ValueError(k)
                    setattr(self, k, z[k])
        self.delta = self.y[:, 1, 0] - self.y[:, 0, 0]
        self.standard = np.array(
            [p["rule"] == "PFA" and p["workload"] == "inbound" for p in self.pairs]
        )
        self.primary = self.standard & np.array(
            [int(p["offered"]) in (125, 2000) for p in self.pairs]
        )
        self.base = np.array([p["base"] for p in self.pairs])

    def split(self, fold):
        if fold not in (1, 2, 3):
            raise ValueError("Invalid fold")
        role = np.array([p["roles"][fold - 1] for p in self.pairs])
        result = tuple(np.flatnonzero(role == k) for k in ("fit", "stop", "assess"))
        if sum(len(set(self.base[i])) for i in result) != 178 or sum(map(len, result)) != len(role):
            raise ValueError("Overlapping or missing roles")
        return result

    def weight(self, ids):
        _, idx, n = np.unique(self.base[ids], return_inverse=True, return_counts=True)
        return 1 / (len(n) * n[idx])

    def average(self, ids, values):
        return np.average(values, axis=0, weights=self.weight(ids))


if __name__ == "__main__":
    compile_panel()
