"""Blind source validation and development map materialization."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import re
import zipfile
from xml.etree import ElementTree as ET

import numpy as np

from .phase6_campaign import ROOT, OUT, read, freeze, sha
from .phase6_replay import lengths, MIN_LENGTH
from .r4p5_banks import inventory, d
from .r4p5_build import f, read_graph, features, verify
from .net_v2 import audit_network
from .r4d_report import categories, network_digest


def turn_codes(g, src, dst):
    ids = np.array([a.road for a in g.arcs])
    u, v = np.array([(a.u, a.v) for a in g.arcs]).T
    if not np.array_equal(v[src], u[dst]):
        raise ValueError("Turn disconnected")
    back = u[src] == v[dst]
    same = ids[src] == ids[dst]
    if np.any(same & ~back):
        raise ValueError("Road identity conflict")
    return np.where(same, 2, back.astype(int)).astype(np.uint8)


def audit_turns(g, net, log):
    if categories(log) & {"junction_shape", "other"}:
        raise ValueError("Geometry warning")
    old, new, _, floor = lengths(net)
    if any(a.length < MIN_LENGTH for a in g.arcs):
        raise ValueError("Subminimum source arc")
    flags = set(re.findall("turnarounds computation at junction '([^']+)'", log.decode()))
    seen = set()
    totals = Counter()
    for c in net.findall("connection"):
        if c.get("from").startswith(":"):
            continue
        a, b = [g.arcs[int(c.get(k)[1:])] for k in ("from", "to")]
        if a.v != b.u or c.get("state") not in ("m", "M", "="):
            raise ValueError("Movement inconsistency")
        flagged = str(a.v) in flags
        if flagged:
            seen.add(str(a.v))
        marked = c.get("dir") in ("t", "T")
        if a.road == b.road:
            if a.u != b.v or not marked:
                raise ValueError("Physical reversal not verified")
            totals["reverse"] += 1
        elif a.u == b.v:
            if flagged and not marked and c.get("dir") not in ("l", "r"):
                raise ValueError("Unexpected parallel movement")
            totals["parallel"] += 1
        elif marked:
            if flagged:
                raise ValueError("Ambiguous non-return")
            totals["geometric_turnaround"] += 1
        else:
            totals["ordinary"] += 1
    if seen != flags:
        raise ValueError("Untraceable warning")
    return dict(
        totals=totals, floors=floor, arc_count=len(old), min_m=min(new.values()), flagged=len(flags)
    )


def save(g, arrays, key):
    a = dict(arrays)
    codes = turn_codes(g, a["src"], a["dst"])
    np.testing.assert_array_equal(codes > 0, a["edge"][:, 2] > 0)
    a["return_kind"] = codes
    dest = OUT / "panel" / "maps" / (key + ".npz")
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, **{k: v.astype("f") if v.dtype.kind == "f" else v for k, v in a.items()}
    )
    tmp.replace(dest)
    return sha(dest)


def city_job(job):
    role, meta, widths = job
    city = meta["city"]
    links = list(d.roads(meta))
    out = []
    for w in widths:
        km = float(w)
        g, _ = d.connected(links, km)
        cfg = next(d.scenarios(g))
        scale = np.array([111320 * np.cos(np.deg2rad(meta["center"][1])), 111320])
        if (
            cfg.rule != "PFA"
            or len(g.arcs) > 7592
            or np.min(abs((np.array(meta["bounds"]).reshape(2, 2) - meta["center"]) * scale))
            < km * 500
        ):
            raise ValueError("Unsupported window " + city)
        dev = role == "development"
        src = (d.ROOT if dev else ROOT / "sealed" / role) / city / w
        archives = sorted(src.glob("*.zip"))
        if len(archives) != (4 if dev else 8):
            raise ValueError("Incomplete inventory")
        digests = set()
        logs = set()
        for path in archives:
            with zipfile.ZipFile(path) as z:
                raw = z.read("base.net.xml")
                digests.add(network_digest(raw))
                logs.add(z.read("netconvert.log"))
        if len(digests) != 1 or len(logs) != 1:
            raise ValueError("Network or warning drift " + city)
        with TemporaryDirectory(dir=OUT) as folder:
            path = Path(folder) / "base.net.xml"
            path.write_bytes(raw)
            audit_network(g, cfg.policy, path)
        evidence = audit_turns(g, ET.fromstring(raw), logs.pop())
        item = dict(city=city, width=w, role=role, graph=g.digest, net=digests.pop(), **evidence)
        if dev:
            rec = read(src / "record.json")
            if rec["graph"] != g.digest or sorted(
                (x["seed"], x["load"]) for x in rec["cases"]
            ) != sorted((seed, n) for seed in d.SEEDS for n in d.LOADS):
                raise ValueError("Invalid bank identity")
            for x in rec["cases"]:
                if sha(src / x["file"]) != x["sha"]:
                    raise ValueError("Archive drift")
            key = sha(src / "record.json")
            if sha(src / "2000.npz") != rec["features"]["2000"]:
                raise ValueError("Changed map")
            a = features(g, d.settings(cfg.policy), km)
            with np.load(src / "2000.npz") as b:
                verify(a, b)
                a["common"] = b["common"]
            item.update(key=key, file=save(g, a, key))
        out.append(item)
    print(role, city, len(out), flush=True)
    return out


def synthetic():
    f.verify()
    prior = read(ROOT / "panel/index.json")
    files = {}
    with zipfile.ZipFile(f.BUNDLE) as z:
        meta = {x["key"]: x for x in f.rows(z, "inputs")}
        for r in prior["rows"]:
            if r["real"]:
                continue
            k = r["key"]
            path = ROOT / "panel" / "maps" / (k + ".npz")
            if sha(path) != prior["files"][k]:
                raise ValueError("Synthetic feature drift")
            g, c = read_graph(z, meta[k])
            if any(a.length < MIN_LENGTH for a in g.arcs):
                raise ValueError("Synthetic subminimum road")
            with np.load(path) as a:
                np.testing.assert_array_equal(
                    np.array(g.movements)[np.asarray(c["mask"])], np.stack([a["src"], a["dst"]], 1)
                )
                files[k] = save(g, a, k)
    return files


def main():
    (OUT / "panel" / "maps").mkdir(parents=True, exist_ok=True)
    elig = read(ROOT / "eligibility_sensitivity.json")
    sources = {x["city"]: x for x in inventory()}
    jobs = []
    overlap = read(ROOT / "overlap.json")
    if overlap["clashes"] or len(overlap["counts"]) != 64:
        raise ValueError("Source overlap")
    for role in ("development", "calibration", "confirmation"):
        windows = elig[role]["windows"]
        for city in sorted({c for c, _ in windows}):
            if sources[city]["role"] != role or city not in overlap["counts"]:
                raise ValueError("Wrong role")
            jobs.append((role, sources[city], [w for c, w in windows if c == city]))
    with ProcessPoolExecutor(2) as pool:
        work = [pool.submit(city_job, x) for x in jobs]
        real = []
        for job, future in zip(jobs, work):
            try:
                batch = future.result()
                freeze(OUT / "qc" / (job[1]["city"] + ".json"), batch)
                real.extend(batch)
            except Exception as e:
                print("Failure", job[1]["city"], repr(e), flush=True)
    files = synthetic()
    if len(real) != 96 or len(files) != 1050:
        raise ValueError("Incomplete audit")
    freeze(
        OUT / "audit.json",
        dict(
            real=real, files=files, source=sha(Path(__file__)), overlap=sha(ROOT / "overlap.json")
        ),
    )


if __name__ == "__main__":
    (OUT / "qc").mkdir(parents=True, exist_ok=True)
    main()
