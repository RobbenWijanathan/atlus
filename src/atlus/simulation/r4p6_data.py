"""Shared route adapter and audited development targets."""

import json
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from .r4p5_data import Panel as Base, sha, encode, decode, duration

ROOT = Path("dataset/outputs/r4p6b")
A = ROOT.parent / "r4p6a"
REPORT = Path("dataset/reports/mobility_data_pilot")


def schedule(kinds):
    jobs = [("B", k, f, 71) for f in (1, 2, 3) for k in kinds]
    if "N" in kinds:
        jobs.extend(("B", "D", f, 71) for f in (1, 2, 3))
    return jobs + [("B", k, 0, s) for s in (71, 173) for k in kinds]


def attach(a, b):
    length = a["arc"][:, 0].astype("f")
    flow = b["flow"].astype("f")
    turn = b["edge"][:, 6].astype("f")
    code = a["return_kind"]
    for name in ("src", "dst"):
        np.testing.assert_array_equal(a[name], b[name])
    if (
        (flow < 0).any()
        or (turn < 0).any()
        or (length <= 0).any()
        or not np.isin(code, [0, 1, 2]).all()
    ):
        raise ValueError("Invalid assignment")
    exposure = flow / np.maximum(length, 5)

    def share(x, mask):
        return x[mask].sum(dtype=float) / x.sum(dtype=float) if x.any() else 0.0

    extras = [
        *(np.mean(length < t) for t in (5, 10)),
        *(share(flow, length < t) for t in (5, 10)),
        np.quantile(exposure, 0.95, method="inverted_cdf"),
        exposure.max(),
        share(turn, code == 1),
        share(turn, code == 2),
    ]
    e = a["edge"]
    x = b["common"]
    data = dict(
        common=np.r_[x[:-9], extras, x[-9:]],
        table=a["table"],
        arc=np.c_[a["arc"], flow, exposure],
        edge=np.c_[e[:, :2], code == 1, code == 2, e[:, 3:], turn],
        pixel=b["pixel"],
        image=b["image"],
        **{k: a[k] for k in ("src", "dst", "road", "length", "region")},
    )
    if (
        data["common"].shape != (280,)
        or data["arc"].shape[1] != 24
        or data["edge"].shape[1] != 8
        or data["image"].shape != (len(data["pixel"]), 32)
        or len(np.unique(data["pixel"])) != len(data["pixel"])
    ):
        raise ValueError("Phase 6 schema")
    data = {k: v.astype("f") if v.dtype.kind == "f" else v for k, v in data.items()}
    if any(not np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite inputs")
    return data


class Panel(Base):
    def __init__(self, root=ROOT / "panel"):
        super().__init__(root)
        self.risk = np.asarray([r["risk"] for r in self.rows])
        if (
            self.n != 1101
            or self.profile.sum() != 519
            or not self.mixed
            or len(set(self.group[self.real])) != 32
            or len(set(self.group[~self.real])) != 177
            or self.x["B"].shape != (1101, 280)
            or self.risk[~self.profile].any()
        ):
            raise ValueError("Development contract")

    def risk_weights(self, ids):
        mask = self.profile[ids]
        result = np.zeros(len(ids))
        result[mask] = self.weights(ids[mask])
        return result


def build():
    for line in (REPORT / "r4_phase6b_design.sha256").read_text().splitlines():
        digest, path = line.split()
        if sha(Path(path)) != digest:
            raise ValueError(path)
    evidence = json.loads((REPORT / "r4_phase6b_evidence.json").read_bytes())
    lock = A / "phase6b_static_hashes.json"
    if sha(A / "development.zip") != evidence["archive"] or sha(lock) != evidence["cache_manifest"]:
        raise ValueError("Release drift")
    static = json.loads(lock.read_bytes())
    dest = ROOT / "panel"
    (dest / "maps").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(A / "development.zip") as z:
        panel = json.loads(z.read("panel/index.json"))
        scores = json.loads(z.read("verified.json"))
    rows = panel["rows"]
    if len(scores) != 3288 or Counter(
        h for r in rows for bank in r["bank_ids"] for h in bank
    ) != Counter(scores.keys()):
        raise ValueError("Bank mismatch")
    for r in rows:
        key = r["key"]
        a = A / "panel/maps" / (key + ".npz")
        b = (
            ROOT.parent / "r4d" / r["group"] / str(r["width"]) / "2000.npz"
            if r["real"]
            else ROOT.parent / "r4b/features" / (key + ".npz")
        )
        if sha(a) != panel["files"][key] or sha(b) != static[key]:
            raise ValueError(key)
        path = dest / "maps" / a.name
        with np.load(a) as first, np.load(b) as second:
            data = attach(dict(first), dict(second))
        np.savez_compressed(path, **data)
        panel["files"][key] = sha(path)
        banks = r["bank_ids"]
        y = np.array(
            [[[scores[h][k] for k in ("points", "completion")] for h in load] for load in banks]
        )
        if r["profile"] != (len(banks) == 2) or r["profile"] != (
            r["rate"] == 2000 and r["work"] == "inbound" and r["rule"] == "PFA"
        ):
            raise ValueError("Ambiguous scenario")
        target = np.broadcast_to(y.mean(1) / 100, (2, 2))
        np.testing.assert_allclose(target, r["y"])
        r["y"] = target.tolist()
        r["risk"] = [0.0, 0.0]
        if r["profile"]:
            r["risk"] = [
                float(np.mean(y[0, :, 1] - y[1, :, 1] >= 10 - 1e-9)),
                float(np.mean([scores[h]["state"] == "standstill" for h in banks[1]])),
            ]
            np.testing.assert_allclose(r["risk"], [r["severe_frequency"], r["stall_frequency"]])
    panel["release"] = [evidence["archive"], evidence["cache_manifest"]]
    tmp = dest / "index.tmp"
    tmp.write_text(json.dumps(panel, sort_keys=True, allow_nan=False))
    tmp.replace(dest / "index.json")
    print(Panel().signature)


if __name__ == "__main__":
    build()
