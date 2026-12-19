"""Reference-complete OSM corridor extracts. Bounds are west, south, east, north."""

from itertools import pairwise
from pathlib import Path
import xml.etree.ElementTree as ET

import osmium

from atlus.data import file_hash


def validate_site(site):
    if site["side"] not in ("left", "right"):
        raise ValueError("Invalid driving side")
    w, s, e, n = site["bounds"]
    a, b, c, d = site["core"]
    if not (-180 <= w < a < c < e <= 180 and -90 <= s < b < d < n <= 90):
        raise ValueError("Reporting core needs a buffer")
    if not site["movements"] or len(site["corridor"]) != 2:
        raise ValueError("Incomplete movement inventory")
    if set(site["junctions"]) != {m["junction"] for m in site["movements"]}:
        raise ValueError("Movement inventory differs from planned junctions")
    pairs = [(m["from"], m["to"]) for m in site["movements"]]
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate movement")


def intersects(a, b, bounds):
    """Clip a segment against both box axes, retaining common parameter range."""
    lo, hi = 0.0, 1.0
    for x, y, left, right in zip(a, b, bounds[:2], bounds[2:]):
        if x == y:
            if not left <= x <= right:
                return False
        else:
            t, u = sorted(((left - x) / (y - x), (right - x) / (y - x)))
            lo, hi = max(lo, t), min(hi, u)
    return lo <= hi


def audit_refs(path):
    root = ET.parse(path).getroot()
    ids = {(obj.tag, obj.get("id")) for obj in root}
    refs = {
        (m.get("type", "node"), m.get("ref"))
        for obj in root
        for m in obj
        if m.tag in ("member", "nd")
    }
    if refs - ids:
        raise ValueError(f"Missing references {sorted(refs - ids)[:5]}")
    return {tag: len(root.findall(tag)) for tag in ("node", "way", "relation")}


def extract(site, output):
    validate_site(site)
    source = Path(site["archive"])
    if file_hash(source) != site["sha256"]:
        raise ValueError("Wrong archive version")
    w, s, e, n = site["bounds"]
    selected = set()
    reader = osmium.FileProcessor(str(source)).with_locations("sparse_mem_array")
    reader = reader.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY | osmium.osm.RELATION))
    with osmium.BackReferenceWriter(str(output), str(source), remove_tags=False) as writer:
        for obj in reader:
            if obj.is_way() and "highway" in obj.tags:
                pts = [(p.lon, p.lat) for p in obj.nodes]
                if not pts or not any(w <= x <= e and s <= y <= n for x, y in pts):
                    if not any(
                        intersects(a, b, site["bounds"])
                        for a, b in pairwise(pts)
                        if max(a[0], b[0]) >= w and min(a[0], b[0]) <= e
                    ):
                        continue
                selected.add(obj.id)
                writer.add_way(obj)
            elif obj.is_relation() and obj.tags.get("type") == "restriction":
                if any(m.type == "w" and m.ref in selected for m in obj.members):
                    writer.add_relation(obj)
    if not selected:
        raise ValueError("No highway ways selected")
    return audit_refs(output)
