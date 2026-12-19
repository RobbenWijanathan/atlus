"""Development only. Distinguish source length from external lane length."""

import json
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from .p7_data import ROOT, sha
from .phase6d_proxies import auc
from .phase6d_stats import Cities
from .p7_evaluate import read

A = ROOT.parent / "r4p6a"


@lru_cache(None)
def ledger():
    return read(A / "verified.json")


def exposure(r):
    key = r["key"]
    path = ROOT / "panel/maps" / (key + ".npz")
    with np.load(path) as z:
        source = z["arc"][:, 0]
        visits = z["arc"][:, 22].astype("d")
        np.testing.assert_allclose(visits[z["live"]], z["route"])
    bank = r["bank_ids"][1][0]
    p = A / "banks" / (bank + ".zip")
    if sha(p) != ledger()[bank]["sha"]:
        raise ValueError("Run receipt")
    external = np.full(len(source), np.nan)
    with zipfile.ZipFile(p) as z, z.open("base.net.xml") as f:
        for _, e in ET.iterparse(f, events=["end"]):
            if e.tag != "edge":
                continue
            name = e.get("id")
            if name.startswith("e"):
                i = int(name[1:])
                if (
                    len(e.findall("lane")) != 1
                    or not 0 <= i < len(external)
                    or np.isfinite(external[i])
                ):
                    raise ValueError("Edge mismatch")
                external[i] = float(e.find("lane").get("length"))
            e.clear()
    if not np.all(np.isfinite(external) & (external > 0)) or visits.sum() <= 0:
        raise ValueError("Invalid coverage")
    out = dict(
        key=key,
        group=r["group"],
        real=r["real"],
        width=r["width"],
        visits=visits.sum(),
        rate=float(np.mean(np.asarray(r["repeat_risk"])[2:, 1])) if r["real"] else None,
    )
    for kind, x in [("source", source), ("external", external)]:
        for label, cut in [("short", 7.5), ("tiny", 0.21)]:
            out[kind + "_" + label] = visits[x < cut].sum() / visits.sum()
    return out


def run():
    panel = read(ROOT / "panel/index.json")
    rows = [r for r in panel["rows"] if r["profile"]]
    if len(rows) != 519 or any(
        sha(ROOT / "panel/maps" / (r["key"] + ".npz")) != panel["files"][r["key"]] for r in rows
    ):
        raise ValueError("Panel drift")
    with ProcessPoolExecutor(3) as pool:
        obs = list(pool.map(exposure, rows, chunksize=3))
    out = {"data": obs, "summary": {}}
    for k in ("source_short", "external_short", "source_tiny", "external_tiny"):
        summary = {}
        for real, domain in [(False, "synthetic"), (True, "real")]:
            a = [r for r in obs if r["real"] == real]
            x = np.array([r[k] for r in a])
            groups = np.array([r["group"] for r in a])
            summary[domain] = dict(
                pooled=float(np.average(x, weights=[r["visits"] for r in a])),
                any=int((x > 0).sum()),
                n=len(a),
                max=float(x.max()),
                median=float(np.median(x)),
                group_mean=float(np.mean([x[groups == g].mean() for g in np.unique(groups)])),
            )
        summary["outside"] = int((x > summary["synthetic"]["max"]).sum())
        for width in (None, 2.5, 5.0):
            b = [r for r in a if width is None or r["width"] == width]
            obj = auc(
                np.array([r[k] for r in b]),
                np.array([r["rate"] for r in b]),
                Cities([r["group"] for r in b]),
            )
            summary[str(width)] = obj
        print(k, summary, flush=True)
        out["summary"][k] = summary
    (ROOT / "storage.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
