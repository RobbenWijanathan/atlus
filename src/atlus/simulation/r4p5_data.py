"""Shared target, group weighting, splits, stopping and assessment. No simulator imports."""

from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path("dataset/outputs/r4p5")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def encode(y, offset):
    r = y - offset[:, None, :]
    return np.c_[r.mean(1), (r[:, 0] - r[:, 1]) / np.sqrt(2)]


def decode(raw, offset, profile, project=True):
    mean, half = raw[:, :2] + offset, raw[:, 2:] * profile[:, None] / np.sqrt(2)
    y = np.stack([mean + half, mean - half], 1)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite predictions")
    if not project:
        return y
    return np.where((y[:, :, :1] > y[:, :, 1:]), y.mean(2, keepdims=True), y).clip(0, 1)


class Panel:
    def __init__(self, root=ROOT / "panel"):
        self.root = Path(root)
        self.signature = sha(self.root / "index.json")
        obj = json.loads((self.root / "index.json").read_bytes())
        self.rows = obj["rows"]
        self.mixed = obj["mixed"]
        self.paths = []
        tables = []
        for r in self.rows:
            k = r["key"]
            path = self.root / "maps" / (k + ".npz")
            if sha(path) != obj["files"][k]:
                raise ValueError("Changed map " + k)
            self.paths.append(path)
            with np.load(path) as z:
                tables.append((z["table"], z["common"]))
        self.x = dict(zip("AB", map(np.stack, zip(*tables))))
        self.y = np.array([r["y"] for r in self.rows])
        for key in ("real", "group", "roles", "profile", "weight"):
            setattr(self, key, np.array([r[key] for r in self.rows]))
        self.n = len(self.rows)
        self.trainable = self.mixed | ~self.real
        self.b = {"A": np.zeros((self.n, 2)), "B": self.x["B"][:, [0, 2]]}
        np.testing.assert_allclose(self.x["A"][:, -9:], self.x["B"][:, -9:])
        if self.y.shape != (self.n, 2, 2) or np.any(self.y[:, :, 0] > self.y[:, :, 1] + 1e-8):
            raise ValueError("Bad service targets")
        for f in (1, 2, 3):
            sets = [set(self.group[ids]) for ids in self.split(f)]
            if any(a & b for j, a in enumerate(sets) for b in sets[:j]):
                raise ValueError("Group crossed roles")

    def split(self, fold):
        if fold == 0:
            return np.flatnonzero(self.trainable), np.array([], int), np.array([], int)
        roles = self.roles[:, fold - 1]
        return (
            np.flatnonzero((roles == "fit") & self.trainable),
            np.flatnonzero((roles == "stop") & self.trainable & self.profile),
            np.flatnonzero(roles == "assess"),
        )

    def weights(self, ids, training=False):
        g = self.group[ids]
        domain = self.real[ids]
        w = np.zeros(len(ids))
        domains = np.unique(domain)
        for real in domains:
            groups = np.unique(g[domain == real])
            for name in groups:
                mask = g == name
                v = self.weight[ids[mask]] if training else np.ones(mask.sum())
                w[mask] = v / v.sum() / len(groups) / len(domains)
        return w

    def score(self, ids, y):
        err = (y - self.y[ids]) * 100
        scores = []
        for real in np.unique(self.real[ids]):
            k = np.flatnonzero(self.real[ids] == real)
            w = self.weights(ids[k])
            terms = list(np.average(abs(err[k]).mean(1), axis=0, weights=w) / 2)
            terms.append(w @ abs(err[k, 0, 0] - err[k, 1, 0]) / 2)
            if not real:
                if any(
                    self.rows[ids[i]]["pair"] != self.rows[ids[j]]["pair"]
                    for i, j in zip(k[::2], k[1::2], strict=True)
                ):
                    raise ValueError("Mismatched edit")
                terms.append(
                    (2 * w[::2]) @ abs(err[k[1::2], :, 0] - err[k[::2], :, 0]).mean(1) / 0.5
                )
            scores.append(np.mean(terms))
        return float(np.mean(scores))


def stopping(panel, ids, raw, tier):
    return panel.score(ids, decode(raw, panel.b[tier][ids], panel.profile[ids]))


def duration(root, kind, tier):
    return int(
        np.median(
            [
                json.loads((root / f"{tier}{kind}{f}-71" / "history.json").read_bytes())["best"]
                for f in (1, 2, 3)
            ]
        )
    )


def schedule(kinds):
    return [(tier, k, f, 71) for f in (1, 2, 3) for k in kinds for tier in "AB"] + [
        (tier, k, 0, s) for s in (71, 173) for tier in "BA" for k in kinds
    ]
