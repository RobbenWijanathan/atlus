"""Spatial sampling feasibility only. No population, observed traffic or simulation outcomes."""

import csv
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh

from .tiles import catalog


def probes(width_km):
    axis = np.arange(-width_km * 500 + 125, width_km * 500, 250)
    return sh.points(np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2))


def check(row, samples):
    raw = (Path("dataset") / row["graph_path"]).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != row["graph_sha256"]:
        raise ValueError(row["city_id"])
    root = ET.fromstring(raw)
    keys = {k.get("id"): k.get("attr.name") for k in root.findall("{*}key")}
    graph = root.find("{*}graph")

    def attrs(e):
        return {keys[d.get("key")]: d.text for d in e.findall("{*}data")}

    meta = attrs(graph)
    center = np.array([float(meta["crop_centre_lon"]), float(meta["crop_centre_lat"])])
    scale = np.array([111320 * math.cos(math.radians(center[1])), 111320])
    nodes = {}
    for n in graph.findall("{*}node"):
        a = attrs(n)
        nodes[n.get("id")] = (float(a["x"]), float(a["y"]))
    used, shapes, straight = set(), [], []
    for e in graph.findall("{*}edge"):
        u, v = e.get("source"), e.get("target")
        a = attrs(e)
        if u == v or a.get("access") in ("private", "no") or float(a["length"]) <= 0:
            continue
        used.update((u, v))
        if a.get("geometry"):
            shapes.append(a["geometry"])
        else:
            straight.append([nodes[u], nodes[v]])
    coords = (np.array([nodes[n] for n in used]) - center) * scale
    lines = list(sh.from_wkt(shapes))
    if straight:
        lines.extend(sh.linestrings(straight))
    roads = sh.transform(lines, lambda xy: (xy - center) * scale)
    result = dict(
        city_id=row["city_id"],
        half_width_km=meta["crop_half_width_km"],
        min_extent_km=round(min(*coords.max(axis=0), *(-coords.min(axis=0))) / 1000, 3),
    )
    for kind, geometries in [("road", roads), ("node", sh.points(coords))]:
        tree = sh.STRtree(geometries)
        for width, points in samples.items():
            distances = sh.distance(points, tree.geometries[tree.nearest(points)])
            for radius in (250, 500, 1000):
                result[f"{kind}_{width}km_{radius}m"] = float(np.mean(distances <= radius))
    return result


if __name__ == "__main__":
    grids = {width: probes(width) for width in (10, 16)}
    rows = [check(row, grids) for row in catalog()]
    out = Path("dataset/reports/mobility_data_pilot/geometry_preflight.csv")
    with out.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in list(rows[0])[1:]:
        values = np.array([float(row[key]) for row in rows])
        print(key, np.quantile(values, [0.1, 0.5, 0.9]), int(sum(values >= 0.9)))
