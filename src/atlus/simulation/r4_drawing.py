"""Compile a supplied directed drawing and its service mask in the SAME metric frame."""

from dataclasses import replace
from math import sqrt
import numpy as np
import shapely as sh
from pyproj import Geod, Transformer

from .graph_v2 import Frame, compile_graph
from .r4_demand import Domain


def transform(drawing, polygon, anchor, fn):
    def point(p):
        return tuple(map(float, fn(*p)))

    return (
        replace(
            drawing,
            links=tuple(
                replace(link, points=tuple(map(point, link.points))) for link in drawing.links
            ),
            nodes=tuple((k, point(xy)) for k, xy in drawing.nodes),
        ),
        sh.transform(polygon, fn, interleaved=False),
        None if anchor is None else point(anchor),
    )


def geographic(drawing, polygon, anchor=None):
    """Project lon,lat degrees to a local equidistant frame. No road clipping."""
    if not polygon.is_valid or polygon.is_empty or polygon.has_z:
        raise ValueError("Invalid geographic mask")
    x, y = polygon.centroid.coords[0]
    crs = f"+proj=aeqd +lat_0={y} +lon_0={x} +datum=WGS84 +units=m"
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    geod = Geod(ellps="WGS84")
    worst = 0.0

    def check(xy):
        nonlocal worst
        lon, lat = np.asarray(xy).T
        if (np.abs(lon) > 180).any() or (np.abs(lat) > 90).any() or np.ptp(lon) > 180:
            raise ValueError("Unsupported coordinate range")
        u, v = tr.transform(lon, lat, errcheck=True)
        _, _, length = geod.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
        length = np.asarray(length)
        take = length > 0
        error = np.abs(np.hypot(np.diff(u), np.diff(v))[take] / length[take] - 1)
        worst = max(worst, float(np.max(error, initial=0)))
        if not np.isfinite(worst) or worst > 0.01:
            raise ValueError("Projection error exceeds 1%")

    for part in sh.get_parts(polygon):
        for ring in sh.get_rings(part):
            check(sh.get_coordinates(ring))
    for link in drawing.links:
        check(link.points)
    return (
        *transform(drawing, polygon, anchor, tr.transform),
        dict(crs=crs, max_relative_error=worst),
    )


def compile_area(drawing, polygon, anchor=None, *, coverage="unknown", units="m", canonical=False):
    """Preserve the supplied mask across edits. For canonical shapes scale to 100 km²."""
    audit = dict(units=units, canonical=canonical)
    if units == "WGS84":
        drawing, polygon, anchor, projection = geographic(drawing, polygon, anchor)
        audit.update(projection)
    elif units not in ("m", "km"):
        raise ValueError("Physical units required")
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
        raise ValueError("Invalid service area")
    x, y = polygon.centroid.coords[0]
    scale = sqrt(100e6 / polygon.area) if canonical else (1000 if units == "km" else 1)
    drawing, polygon, anchor = transform(
        drawing, polygon, anchor, lambda a, b: ((a - x) * scale, (b - y) * scale)
    )
    domain = Domain(polygon, anchor, coverage)
    frame = Frame(half_m=max(abs(v) for v in polygon.bounds))
    graph = compile_graph(drawing, frame) if drawing.links else None
    audit.update(
        center=(x, y), metres_per_unit=scale, area_km2=domain.km2, diameter_m=domain.diameter
    )
    return graph, domain, audit
