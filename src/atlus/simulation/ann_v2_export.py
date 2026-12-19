"""Build local, audited Colab inputs without writing in the acquisition directory."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import numpy as np

from .ann_v2_bundle import (
    PROTOCOL,
    VERSION,
    POLICIES,
    LOADS,
    SHARED,
    sha,
    inputs,
    dump,
    check_labels,
    open_bundle,
)
from .ann_v2_data import ProbeCache, pack
from .campaign_v2 import BASE, validate_files, name, locate, ROOT
from .graph_v2 import from_catalog
from .tiles import catalog
from .policy_v2 import realize

DEST = ROOT / "ann_inbound_v2"


def halted(path, n):
    sums = np.zeros((2, n))
    with gzip.open(path) as f:
        for _, block in ET.iterparse(f):
            if block.tag != "interval":
                continue
            for e in block:
                key = e.get("id")
                if key.startswith(":"):
                    continue
                i = int(key[1:])
                sums[0, i] += float(e.get("waitingTime", 0))
                sums[1, i] += float(e.get("sampledSeconds", 0))
            block.clear()
    good = sums[1] > 0
    if np.any(sums[0] > sums[1] + 0.001):
        raise ValueError("Invalid halted time")
    value = np.full(n, np.nan, np.float32)
    value[good] = np.minimum(1, sums[0, good] / sums[1, good])
    return value


def build(city, cells, row, dest):
    root = BASE / city
    completed = json.loads((root / "complete.json").read_bytes())
    if completed != dict(protocol=PROTOCOL, verified=len(cells)):
        raise ValueError("Incomplete city")
    g = from_catalog(row)
    info = cells[0]
    meta = dict(
        city=city,
        group=info["group"],
        fold=info["fold"],
        order=info["acquisition_order"],
        role="development",
        panel=info["panel"],
        graph=g.digest,
        source=row["graph_sha256"],
        version=VERSION,
        protocol=PROTOCOL,
        compiler=sha(Path(__file__).with_name("ann_v2_data.py")),
        exporter=sha(Path(__file__)),
    )
    final = dest / city
    if final.exists():
        saved = json.loads((final / "meta.json").read_bytes())
        if saved != dict(meta, x=sha(final / "x.npz"), y=sha(final / "y.npz")):
            raise ValueError("Changed cached map " + city)
        return saved
    labels = np.full((8, 4, 2, 2, 2), np.nan, np.float64)
    aux = np.full((8, 4, 2, 2, len(g.arcs)), np.nan, np.float32)
    static = {}
    cache = ProbeCache(g, "inbound")
    for code in POLICIES:
        folder = root / ("network-" + code)
        net = folder / "base.net.xml"
        conversion = json.loads((folder / "conversion.json").read_bytes())
        if conversion["graph"] != g.digest or sha(net) != conversion["sha256"]:
            raise ValueError("Network changed")
        x = inputs(pack(g, realize(g, code), "inbound", 4000, net, cache=cache))
        for k, v in x.items():
            if k in SHARED and k in static:
                if not np.array_equal(static[k], v):
                    raise ValueError("Different physical drawing")
                continue
            static[k if k in SHARED else code + k] = v
    for c in cells:
        folder = BASE / name(c)
        result = json.loads((folder / "verified.json").read_bytes())
        record = result["record"]
        if (
            result["cell"] != c
            or result["protocol"] != PROTOCOL
            or any(record[k] != v for k, v in c.items())
        ):
            raise ValueError("Foreign run")
        if c["policy"] == "LFA":
            continue
        source = locate(c) if result["inherited"] else folder
        validate_files(source, result["hashes"])
        slot = POLICIES.index(c["policy"]), LOADS.index(c["load"]), c["bank"] - 1, c["engine"] - 1
        if np.isfinite(labels[slot]).any():
            raise ValueError("Duplicate target")
        labels[slot] = record["points"] / 100, record["backlog"] >= 0.10
        aux[slot] = halted(source / "links.xml.gz", len(g.arcs))
    check_labels(labels, info["panel"])
    with TemporaryDirectory(dir=dest) as temp:
        tmp = Path(temp) / city
        tmp.mkdir()
        np.savez_compressed(tmp / "x.npz", **static)
        np.savez_compressed(tmp / "y.npz", labels=labels, halted=aux)
        meta.update(x=sha(tmp / "x.npz"), y=sha(tmp / "y.npz"))
        dump(tmp / "meta.json", meta)
        tmp.rename(final)
    return meta


def export(dest, limit=None):
    if sha(BASE / "design.json") != PROTOCOL:
        raise ValueError("Unexpected campaign")
    config = json.loads((BASE / "design.json").read_bytes())
    by_city = defaultdict(list)
    for c in config["cells"]:
        by_city[c["city_id"]].append(c)
    rows = {r["city_id"]: r for r in catalog()}
    dest.mkdir(parents=True, exist_ok=True)
    ready = [k for k in by_city if (BASE / k / "complete.json").exists()]
    # Cycle folds and use smaller graphs first for local integration tests.
    seen = defaultdict(int)
    order = []
    for city in sorted(ready, key=lambda k: (int(rows[k]["edges"]), k)):
        fold = by_city[city][0]["fold"]
        order.append((seen[fold], fold, city))
        seen[fold] += 1
    records = []
    for _, _, city in sorted(order)[:limit]:
        records.append(build(city, by_city[city], rows[city], dest))
        print(len(records), city, flush=True)
    manifest = dict(
        protocol=PROTOCOL,
        version=VERSION,
        policies=list(POLICIES),
        loads=list(LOADS),
        rows=records,
        complete=len(records) == 102,
    )
    dump(dest / "manifest.json", manifest)
    open_bundle(dest, smoke=not manifest["complete"])
    print("Ready", len(records), "of 102, full matrix:", manifest["complete"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    export(args.output, args.limit)
