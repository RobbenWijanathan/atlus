"""Build only development inputs. Never use interventions, selected failure traces or reserves."""

import json
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from .r4p5_build import f, read_graph
from .r4p5_banks import inventory, d
from .p7_features import compile_windows
from .p7_data import ROOT, Panel, sha

O = ROOT.parent
A, B, D = [O / p for p in ("r4p6a", "r4p6b", "r4p6d")]
DEST = ROOT / "panel"
REPORT = Path("dataset/reports/mobility_data_pilot")


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(None)
def inputs():
    z = zipfile.ZipFile(f.BUNDLE)
    return z, {x["key"]: x for x in f.rows(z, "inputs")}


@lru_cache(None)
def cities():
    return {m["city"]: m for m in inventory() if m["role"] == "development"}


def graph(r):
    if r["real"]:
        g, _ = d.connected(list(d.roads(cities()[r["group"]])), float(r["width"]))
        return g, d.settings(next(d.scenarios(g)).policy)
    z, meta = inputs()
    return read_graph(z, meta[r["key"]])


@lru_cache(None)
def ledgers():
    return (
        read(A / "verified.json"),
        read(D / "verified.json")["good"],
        read(A / "phase6b_static_hashes.json"),
    )


def static(r):
    p = (
        O / "r4d" / r["group"] / str(r["width"]) / "2000.npz"
        if r["real"]
        else O / "r4b/features" / (r["key"] + ".npz")
    )
    if sha(p) != ledgers()[2][r["key"]]:
        raise ValueError("Input hash")
    with np.load(p) as z:
        return {k: z[k] for k in ("src", "dst", "arc", "dist", "path", "offsets", "flow", "edge")}


def history(p):
    with zipfile.ZipFile(p) as z:
        steps = ET.fromstring(z.read("summary.xml")).findall("step")
    rows = [
        list(map(int, (x.get("running"), x.get("halting"), x.get("waiting"))))
        for x in steps
        if float(x.get("time")) in range(600, 4201, 600)
    ]
    y = np.array(rows, dtype=float) / 2000
    if (
        y.shape != (7, 3)
        or y.min() < 0
        or (y[:, 0] < y[:, 1]).any()
        or (y[:, 0] + y[:, 2] > 1 + 1e-7).any()
    ):
        raise ValueError("Temporal labels")
    return y


def targets(r, jobs):
    orig, additional, _ = ledgers()
    low, high = map(list, r["bank_ids"])
    if r["real"]:
        if len(low) != 2 or len(jobs) != 8:
            raise ValueError("Real release")
        for j in sorted(jobs, key=lambda x: x["seed"]):
            h = j["digest"]
            if (
                j["key"] != r["key"]
                or j["seed"] != additional[h]["seed"]
                or j["load"] != additional[h]["load"]
                or h in orig
            ):
                raise ValueError("Invalid added job")
            (low if j["load"] == 125 else high).append(h)
    series = []
    ys = []
    events = []
    for a, b in zip(low, high, strict=True):
        pair = []
        for h in (a, b):
            directory, ledger = (A, orig) if h in orig else (D, additional)
            s = ledger[h]
            bank = directory / "banks" / (h + ".zip")
            if sha(bank) != s["sha"]:
                raise ValueError(h)
            pair.append(s)
        x, y = pair
        if x["seed"] != y["seed"] or (x["load"], y["load"]) != (125, 2000):
            raise ValueError("Broken pair")
        series.append(history(bank))
        ys.append([[s["points"] / 100, s["completion"] / 100] for s in pair])
        events.append(
            [int(x["completion"] - y["completion"] >= 10 - 1e-9), int(y["state"] == "standstill")]
        )
    old = r["banks"]
    np.testing.assert_allclose(np.mean(ys[:old], 0), r["y"])
    np.testing.assert_allclose(np.mean(events[:old], 0), r["risk"])
    r.update(
        y=np.mean(ys, 0).tolist(),
        risk=np.mean(events, 0).tolist(),
        time=np.mean(series, 0).tolist(),
        banks=len(low),
        bank_ids=[low, high],
        seeds=[(orig.get(h) or additional[h])["seed"] for h in low],
    )
    if r["real"]:
        r.update(repeat_y=ys, repeat_risk=events, repeat_time=np.asarray(series).tolist())
    for k in (
        "severe",
        "severe_frequency",
        "standstill",
        "stall_frequency",
        "disagreement",
        "cutoff_states",
    ):
        r.pop(k, None)


def process(item):
    r, digest, jobs = item
    path = B / "panel/maps" / (r["key"] + ".npz")
    if sha(path) != digest:
        raise ValueError("Changed base inputs")
    with np.load(path) as z:
        data = {
            k: z[k]
            for k in ("arc", "edge", "src", "dst", "length", "road", "region", "table", "common")
        }
    if r["profile"]:
        raw = static(r)
        for k in ["src", "dst"]:
            np.testing.assert_array_equal(data[k], raw[k])
        g, _ = graph(r)
        w = compile_windows(g, raw, r["width"])
        r["pooled"] = w.pop("pooled").tolist()
        r["overflow"] = int(w.pop("overflow"))
        data.update(w)
        targets(r, jobs)
    else:
        r.update(pooled=[0.0] * 196, time=np.zeros((7, 3)).tolist())
    if any(not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite inputs")
    dest = DEST / "maps" / path.name
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(dest)
    return r, sha(dest)


def build():
    evidence = read(REPORT / "r4_phase7_evidence.json")
    for p, h in evidence["inputs"].items():
        if sha(Path(p)) != h:
            raise ValueError(p)
    if sha(A / "development.zip") != read(REPORT / "r4_phase6b_evidence.json")["archive"]:
        raise ValueError("Original release drift")
    (DEST / "maps").mkdir(parents=True, exist_ok=True)
    meta = read(B / "panel/index.json")
    rows = meta["rows"]
    source = read(A / "panel/index.json")["rows"]
    if len(rows) != 1101 or len({x["key"] for x in rows}) != len(rows):
        raise ValueError("Unexpected base")
    for a, b in zip(rows, source, strict=True):
        if any(
            a[k] != b[k] for k in ("key", "roles", "group", "real", "bank_ids", "profile", "weight")
        ):
            raise ValueError("Original roles")
    jobs = {
        m["key"]: [j for j in m["jobs"] if j["arm"] == "baseline" and j["cohort"] == "fresh"]
        for m in read(D / "manifest.json")
    }
    if set(jobs) != {r["key"] for r in rows if r["real"]}:
        raise ValueError("Wrong additional rows")
    args = [(r, meta["files"][r["key"]], jobs.get(r["key"], [])) for r in rows]
    with ProcessPoolExecutor(6) as pool:
        for i, (r, h) in enumerate(pool.map(process, args, chunksize=3)):
            rows[i] = r
            meta["files"][r["key"]] = h
            if i % 100 == 0:
                print(i, flush=True)
    records = [h for r in rows for bank in r["bank_ids"] for h in bank]
    if len(records) != 3744 or len(set(records)) != 3744:
        raise ValueError("Receipt multiplicity")
    meta["release7"] = evidence["inputs"]
    tmp = DEST / "index.tmp"
    tmp.write_text(json.dumps(meta, sort_keys=True, allow_nan=False))
    tmp.replace(DEST / "index.json")
    p = Panel()
    print(
        p.signature,
        "fresh stalls",
        sum(sum(z[1] for z in r["repeat_risk"][2:]) for r in rows if r["real"]),
    )


if __name__ == "__main__":
    build()
