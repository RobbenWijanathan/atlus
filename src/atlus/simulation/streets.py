"""Prepare city-scale passenger networks from local, versioned regional PBFs."""

from contextlib import ExitStack
from itertools import pairwise
import json
import math
from pathlib import Path

import osmium

from atlus.data import file_hash, write_json
from .network import intersects
from .tiles import ROOT, bounds, catalog

ARCHIVES = Path("dataset/outputs/mobility-data-pilot/driveable-2025")
OUT = ROOT / "streets"


def buffered(row):
    w, s, e, n = bounds(row)
    dy = 500 / 111320
    dx = dy / math.cos(math.radians((s + n) / 2))
    return w - dx, s - dy, e + dx, n + dy


def contains(box, target):
    w, s, e, n = box
    a, b, c, d = target
    return w <= a and s <= b and c <= e and d <= n


def clip(source, regions, out):
    """Scan once per region file. Include complete ways and related restriction members."""
    selected = {city: set() for city in regions}
    reader = (
        osmium.FileProcessor(str(source))
        .with_locations("sparse_mem_array")
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY | osmium.osm.RELATION))
        .with_filter(osmium.filter.KeyFilter("highway", "type"))
    )
    union = out / (source.stem + ".union.osm.pbf")
    with osmium.BackReferenceWriter(str(union), str(source), remove_tags=False) as writer:
        for obj in reader:
            if obj.is_way() and "highway" in obj.tags:
                pts = [(p.lon, p.lat) for p in obj.nodes]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                left, right, bottom, top = min(xs), max(xs), min(ys), max(ys)
                added = False
                for city, box in regions.items():
                    w, s, e, n = box
                    if right < w or left > e or top < s or bottom > n:
                        continue
                    if any(intersects(a, b, box) for a, b in pairwise(pts)):
                        selected[city].add(obj.id)
                        if not added:
                            writer.add_way(obj)
                            added = True
            elif obj.is_relation() and obj.tags.get("type") == "restriction":
                if any(
                    m.type == "w" and any(m.ref in ids for ids in selected.values())
                    for m in obj.members
                ):
                    writer.add_relation(obj)
    with ExitStack() as stack:
        writers = {}
        for city, ids in selected.items():
            if ids:
                path = out / city
                path.mkdir()
                writers[city] = stack.enter_context(
                    osmium.BackReferenceWriter(
                        str(path / "roads.osm"), str(union), remove_tags=False
                    )
                )
        for obj in osmium.FileProcessor(str(union), osmium.osm.WAY | osmium.osm.RELATION):
            for city, writer in writers.items():
                if obj.is_way() and obj.id in selected[city]:
                    writer.add_way(obj)
                elif obj.is_relation() and any(
                    m.type == "w" and m.ref in selected[city] for m in obj.members
                ):
                    writer.add_relation(obj)
    return {city: len(ids) for city, ids in selected.items()}


def main():
    meta = json.loads((ARCHIVES / "archive_collection.json").read_text())
    OUT.mkdir(parents=True, exist_ok=False)
    rows = catalog()
    coverage = {r["city_id"]: dict(status="no_local_archive") for r in rows}
    countries = {r["city"]: r["country"] for r in rows}
    for archive in meta["sources"]:
        source = ARCHIVES / "archives" / archive["archive"]
        if file_hash(source) != archive["archive_sha256"]:
            raise ValueError(f"Wrong snapshot {source}")
        # Archive envelopes include neighbouring countries and ocean.
        regions = {
            r["city_id"]: buffered(r)
            for r in rows
            if r["country"] == countries[archive["city"]]
            and contains(archive["archive_bounds"], buffered(r))
        }
        print(source.name, len(regions), flush=True)
        if not regions:
            continue
        for city, count in clip(source, regions, OUT).items():
            coverage[city] = dict(
                status="extracted" if count else "empty",
                ways=count,
                bounds=regions[city],
                archive=source.name,
                snapshot=meta["snapshot"],
                sha256=archive["archive_sha256"],
            )
        write_json(OUT / "sources.json", coverage)


if __name__ == "__main__":
    main()
