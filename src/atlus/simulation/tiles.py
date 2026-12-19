"""Acquire the exact GHSL tiles for the catalog. Reuse the sibling read-only cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from math import floor
from pathlib import Path
import time
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path("dataset/outputs/simulation/catalog")
CACHE = ROOT / "tiles"
SOURCES = (
    CACHE,
    Path("dataset/outputs/traffic-index-accuracy/population-tiles"),
    Path("../atlus/artifacts/cache/population/source"),
)
KINDS = ("POP", "BUILT_S_NRES")


def catalog():
    with open("dataset/processed/city_manifest.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with open("dataset/traffic_index.csv", encoding="utf-8-sig") as f:
        ids = [r["city_id"] for r in csv.DictReader(f)]
    if (
        len(rows) != 342
        or len(set(ids)) != 342
        or len(ids) != 342
        or sorted(ids) != sorted(r["city_id"] for r in rows)
    ):
        raise ValueError("Catalog identity mismatch")
    return rows


def bounds(row):
    return tuple(float(row[k]) for k in ("min_lon", "min_lat", "max_lon", "max_lat"))


def tiles(box):
    w, s, e, n = box
    rows = range(floor((89.0995835 - n) / 10) + 1, floor((89.0995835 - s) / 10) + 2)
    cols = range(floor((w + 180.007916) / 10) + 1, floor((e + 180.007916) / 10) + 2)
    return [f"R{r}_C{c}" for r, c in product(rows, cols)]


def address(kind, tile):
    group = kind.replace("_NRES", "")
    layer = f"GHS_{kind}_E2020_GLOBE_R2023A_4326_30ss"
    name = f"{layer}_V1_0_{tile}.zip"
    return f"https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_{group}_GLOBE_R2023A/{layer}/V1-0/tiles/{name}"


def locate(kind, tile):
    name = address(kind, tile).split("/")[-1]
    return next(
        (p for d in SOURCES for p in (d / name, d / name.lower()) if p.is_file()), CACHE / name
    )


def fetch(job):
    kind, tile = job
    path = locate(kind, tile)
    if path.exists():
        return True
    for i in range(3):
        try:
            tmp = path.with_suffix(".partial")
            with urlopen(address(kind, tile), timeout=45) as source:
                tmp.write_bytes(source.read())
            with ZipFile(tmp) as z:
                if z.testzip() or len([n for n in z.namelist() if n.lower().endswith(".tif")]) != 1:
                    raise ValueError("Bad tile")
            tmp.replace(path)
            return True
        except Exception as e:
            print(kind, tile, e, flush=True)
            if getattr(e, "code", 0) == 404:
                break
            time.sleep(2**i)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    needed = sorted({t for r in catalog() for t in tiles(bounds(r))})
    missing = [(k, t) for k, t in product(KINDS, needed) if not locate(k, t).exists()]
    print(len(needed), "tiles per layer, missing", len(missing), flush=True)
    if args.download:
        CACHE.mkdir(exist_ok=True, parents=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(fetch, missing))
        print("downloaded", sum(results), "of", len(results))
        if not all(results):
            raise SystemExit(1)
