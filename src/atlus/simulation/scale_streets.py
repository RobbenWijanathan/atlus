"""Same-snapshot centerline coverage experiment. Inventory only, no legal-access claims."""

from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET

import numpy as np
import osmium
import shapely as sh

from .scale_audit import STREETS, REPORT, MAJOR, indexed, read
from .geometry import table

EXTRA = {"tertiary", "tertiary_link", "residential", "unclassified", "living_street"}


def sample(row, source):
    path = STREETS / row["city"] / "roads.osm"
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["extract_sha256"]:
        raise ValueError("Changed extract")
    xml = ET.parse(Path("dataset") / source["graph_path"])
    keys = {k.get("id"): k.get("attr.name") for k in xml.findall("{*}key")}
    meta = {keys[k.get("key")]: k.text for k in xml.findall("{*}graph/{*}data")}
    center = np.array([float(meta["crop_centre_" + k]) for k in ("lon", "lat")])
    scale = np.array([111320 * np.cos(np.deg2rad(center[1])), 111320])
    grid = np.arange(-4875, 5000, 250)
    pts = sh.points(np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2))
    ways = osmium.FileProcessor(str(path)).with_locations("sparse_mem_array")
    ways = ways.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    segments = [[], []]
    for way in ways:
        tags = way.tags
        road = tags.get("highway")
        if (
            road not in MAJOR | EXTRA
            or "motorway" in road
            or tags.get("bridge", "no") not in ("no", "false")
        ):
            continue
        if any(
            tags.get(k) in ("no", "private")
            for k in ("access", "vehicle", "motor_vehicle", "motorcar")
        ):
            continue
        xy = np.asarray([(p.lon, p.lat) for p in way.nodes])
        if len(xy) >= 2:
            segments[int(road in EXTRA)].append(sh.LineString((xy - center) * scale))

    def coverage(lines):
        if not lines:
            return np.zeros(len(pts), dtype=bool)
        ids, dist = sh.STRtree(lines).query_nearest(pts, all_matches=False, return_distance=True)
        mask = np.zeros(len(pts), dtype=bool)
        mask[ids[0]] = dist <= 500
        return mask

    a, b = map(coverage, segments)
    return dict(
        city=row["city"],
        snapshot=row["snapshot"],
        major_ways=len(segments[0]),
        extra_ways=len(segments[1]),
        points=len(pts),
        major=int(a.sum()),
        expanded=int((a | b).sum()),
        gain_pp=100 * np.mean(b & ~a),
    )


if __name__ == "__main__":
    manifest = indexed("dataset/processed/city_manifest.csv")
    results = []
    for row in read(REPORT / "scale_audit.csv"):
        if row["street"] == "extracted":
            results.append(sample(row, manifest[row["city"]]))
            print(results[-1], flush=True)
    table(REPORT / "scale_streets.csv", results)
