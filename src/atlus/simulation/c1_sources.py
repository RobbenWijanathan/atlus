"""C1 development only. Preserve complete DDL service polygons and source references."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from array import array
import json
import os
import numpy as np
import shapely as sh
from pyproj import Transformer
import osmium
from . import r4d_transfer as d
from .r4_sources import boundaries

ROOT = Path("dataset/outputs/c1")


def save(path, obj):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2), encoding="utf8")
    temp.replace(path)


def inventory():
    s = {r["city"]: r for r in d.read(d.REPORT / "r4_sources.csv")}
    old = {r["city"]: r for r in d.read(d.REPORT / "r4_phase5_cities.csv")}
    extracts = d.read(d.REPORT / "r4_extracts.csv")
    selected = list(d.select(extracts, s, d.indexed("dataset/city_catalog.csv")))
    rows = []
    for r in selected:
        k = r["city"]
        if r["exclude"] or (k in old and old[k]["role"] != "development"):
            continue
        assert s[k]["role"] == "development" and s[k]["quarantine_group"] == "0"
        assert k not in old or old[k]["group"] == r["group"]
        r.update(
            ddl=s[k]["ddl_id"],
            split="validation" if old.get(k, {}).get("fold_1") == "assess" else "train",
        )
        rows.append(r)
    return rows


def extract(r):
    k = r["city"]
    folder = ROOT / "sources"
    target = folder / (k + ".npz")
    receipt = target.with_suffix(".json")
    if receipt.exists():
        meta = json.loads(receipt.read_bytes())
        if meta["source"] != r or d.sha(target) != meta["hash"]:
            raise ValueError("Changed source cache")
        return k, meta["segments"]
    lon, lat = r["center"]
    tx = Transformer.from_crs(
        "EPSG:4326", f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m", always_xy=True
    )
    from shapely.ops import transform

    polygon = sh.from_wkb(bytes.fromhex(r["wkb"]))
    if not sh.box(*r["bounds"]).covers(polygon):
        raise ValueError("Urban boundary outside extract")
    poly = transform(tx.transform, polygon)
    if not poly.is_valid or not poly.contains(sh.Point(0, 0)):
        raise ValueError("Invalid service area")
    if d.sha(Path(r["path"])) != r["sha"]:
        raise ValueError("Extract hash")
    ids, coords, bits = array("q"), array("d"), array("B")
    unknown = 0
    ways = osmium.FileProcessor(r["path"]).with_locations("sparse_mem_array")
    for way in ways.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)):
        t = way.tags
        if t.get("highway") not in d.MAJOR | d.EXTRA or any(
            t.get(a) in ("no", "private")
            for a in ("access", "vehicle", "motor_vehicle", "motorcar")
        ):
            continue
        kind = d.direction(t)
        if kind == "unknown":
            unknown += 1
            continue
        flag = 3 if kind in ("both", "default") else 2 if kind == "reverse" else 1
        pts = [(n.ref, n.lon, n.lat) for n in way.nodes]
        for a, b in zip(pts, pts[1:]):
            if a[0] != b[0] and a[1:] != b[1:]:
                ids.extend((a[0], b[0]))
                coords.extend(a[1:] + b[1:])
                bits.append(flag)
    ll = np.frombuffer(coords, dtype=np.float64).reshape(-1, 2)
    xy = np.column_stack(tx.transform(*ll.T)).reshape(-1, 2, 2)
    if not len(bits) or not np.isfinite(xy).all():
        raise ValueError("Invalid projection")
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            ids=np.frombuffer(ids, dtype=np.int64).reshape(-1, 2),
            xy=xy,
            flags=np.frombuffer(bits, dtype=np.uint8),
            polygon=poly.wkb_hex,
        )
    tmp.replace(target)
    save(
        receipt,
        dict(
            source=r,
            segments=len(bits),
            unknown_direction=unknown,
            km2=poly.area / 1e6,
            hash=d.sha(target),
        ),
    )
    return k, len(bits)


def main():
    (ROOT / "sources").mkdir(parents=True, exist_ok=True)
    rows = inventory()
    wanted = {r["ddl"] for r in rows}
    areas = {k: p for k, _, p in boundaries() if k in wanted}
    for r in rows:
        r["wkb"] = areas[r["ddl"]].wkb_hex
    rows.sort(key=lambda r: Path(r["path"]).stat().st_size)
    ledger = ROOT / "sources.json"
    if ledger.exists() and json.loads(ledger.read_bytes()) != rows:
        raise ValueError("Source inventory changed")
    save(ledger, rows)
    from concurrent.futures import as_completed

    with ProcessPoolExecutor(3) as pool:
        jobs = {pool.submit(extract, r): r["city"] for r in rows}
        for f in as_completed(jobs):
            try:
                print(*f.result(), flush=True)
            except Exception as e:
                print(jobs[f], repr(e), flush=True)
                save(ROOT / "sources" / (jobs[f] + ".error.json"), dict(error=repr(e)))


if __name__ == "__main__":
    main()
