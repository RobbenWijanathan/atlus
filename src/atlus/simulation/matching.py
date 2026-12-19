"""Match the original request coordinates to passenger junctions in a SUMO network."""

from collections import defaultdict
import csv
import math
import xml.etree.ElementTree as ET

from pyproj import Transformer

RADIUS = 100


def nearest(grid, x, y, original):
    i, j = math.floor(x / RADIUS), math.floor(y / RADIUS)
    candidates = []
    for a in range(i - 1, i + 2):
        for b in range(j - 1, j + 2):
            for node, nx, ny in grid.get((a, b), ()):
                distance = math.hypot(x - nx, y - ny)
                if distance <= RADIUS:
                    candidates.append((node != original, distance, node))
    if candidates:
        _, distance, node = min(candidates)
        return node, distance
    return None, None


def match(folder, trips):
    allowed = {"from": set(), "to": set()}
    grids = {"from": defaultdict(list), "to": defaultdict(list)}
    for _, element in ET.iterparse(folder / "base.net.xml"):
        if element.tag == "location":
            transform = Transformer.from_crs(
                "EPSG:4326", element.get("projParameter"), always_xy=True
            )
            dx, dy = map(float, element.get("netOffset").split(","))
        elif element.tag == "edge" and element.get("from"):
            for side in allowed:
                allowed[side].add(element.get(side))
        elif element.tag == "junction":
            node = element.get("id")
            x, y = float(element.get("x")), float(element.get("y"))
            for side in allowed:
                if node in allowed[side]:
                    grids[side][math.floor(x / RADIUS), math.floor(y / RADIUS)].append((node, x, y))
        element.clear()
    endpoints = {}
    with (folder / "matches.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["request_id", "from", "from_m", "to", "to_m", "status"])
        for key, trip in trips.items():
            matches = []
            for side in ("from", "to"):
                x, y = transform.transform(float(trip[side + "_lon"]), float(trip[side + "_lat"]))
                matches.extend(nearest(grids[side], x + dx, y + dy, trip[side + "_osm_node"]))
            u, _, v, _ = matches
            status = "missing" if not u or not v else "same" if u == v else "matched"
            if status == "matched":
                endpoints[key] = (u, v)
            writer.writerow([key, *matches, status])
    return endpoints
