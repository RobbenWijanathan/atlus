"""Conservative graph normalization. Never infer traffic, lanes or speed limits."""

import ast
import json
import math
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from pyproj import CRS, Geod, Transformer
from shapely import from_wkt, normalize, to_wkb
from shapely.geometry import LineString, MultiPoint, mapping
from shapely.ops import transform

from .data import file_hash, write_json

CLEANING_VERSION = "road_graph_cleaning_v1"
GEOD = Geod(ellps="WGS84")
MAJOR_ROADS = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
MISSING = {"", "none", "null", "nan", "n/a", "unknown", "signals", "variable"}


def crop_main_roads(graph, lon, lat, half_width_km=10):
    """Reusable centre crop formerly in the one-off root preparation script.

    Retain motorway/trunk/primary/secondary and links, with both nodes inside
    the box. The result is a centre sample, not an official urban boundary.
    Coordinates are longitude/latitude in EPSG:4326; source graph is unchanged.
    """
    import osmnx as ox
    if CRS.from_user_input(graph.graph["crs"]) != CRS.from_epsg(4326):
        raise ValueError("Centre cropping requires EPSG:4326")
    if not all(math.isfinite(v) for v in [lon, lat, half_width_km]) or half_width_km <= 0:
        raise ValueError("Supply finite centre coordinates and a positive half-width in km")
    distance = half_width_km * 1000
    west = GEOD.fwd(lon, lat, 270, distance)[0]
    east = GEOD.fwd(lon, lat, 90, distance)[0]
    south = GEOD.fwd(lon, lat, 180, distance)[1]
    north = GEOD.fwd(lon, lat, 0, distance)[1]
    if not west < east:
        raise ValueError("Crop crosses the date line; review its geometry explicitly")
    keep = [(u, v, key) for u, v, key, data in graph.edges(keys=True, data=True)
            if MAJOR_ROADS.intersection(tag_values(data.get("highway")))]
    cropped = ox.truncate.truncate_graph_bbox(graph.edge_subgraph(keep).copy(),
                                             (west, south, east, north), truncate_by_edge=False)
    if not cropped.number_of_edges():
        raise ValueError("Empty main-road centre crop; review the point and source coverage")
    return cropped


def tag_values(value):
    """OSMnx string lists, JSON lists and scalar tags; no executable parsing."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in MISSING:
            return []
        if value.startswith(("[", "(")):
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Malformed list tag: {value[:100]}") from exc
            if not isinstance(parsed, (list, tuple)) or any(isinstance(x, (dict, list, tuple, set)) for x in parsed):
                raise ValueError("Expected a flat list of scalar tags")
            return sorted({str(x).strip() for x in parsed if str(x).strip().lower() not in MISSING})
        return [value]
    if isinstance(value, (list, tuple)):
        return tag_values(repr(value))
    return [str(value)]


def parse_boolean(value):
    values = [x.lower() for x in tag_values(value)]
    result = []
    for token in values:
        if token in {"true", "yes", "1", "-1"}:
            result.append(True)
        elif token in {"false", "no", "0"}:
            result.append(False)
        else:
            return None
    return result[0] if result and len(set(result)) == 1 else None


def numeric_tag(value, speed=False):
    """Return known alternatives and unparsed tokens; never average list tags."""
    known, unknown = [], []
    for token in tag_values(value):
        for part in token.split(";"):
            text = part.strip().lower()
            multiplier = 1.0
            if speed:
                if text.endswith("mph"):
                    text, multiplier = text[:-3].strip(), 1.609344
                elif text.endswith("km/h"):
                    text = text[:-4].strip()
                elif text.endswith("kph"):
                    text = text[:-3].strip()
            try:
                number = float(text) * multiplier
                if not math.isfinite(number) or number <= 0 or (not speed and number % 1):
                    raise ValueError()
                known.append(number)
            except ValueError:
                unknown.append(part)
    return sorted(set(known)), unknown


def load_graph(path):
    graph = nx.read_graphml(path, node_type=str, force_multigraph=True)
    if not graph.is_directed():
        raise ValueError("Expected directed OSM road graph; direction cannot be reconstructed")
    return nx.MultiDiGraph(graph)


def _number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def clean_graph(graph):
    """Return directed + physical graphs, audit and per-entity edits/issues.

    Topology is preserved in the directed graph. Reciprocal twins are paired
    one-to-one only with equal endpoints, OSM IDs, normalized geometry and length.
    Parallel edges in the same direction are never dropped. Self-loops remain.
    """
    crs = CRS.from_user_input(graph.graph.get("crs", ""))
    if crs != CRS.from_epsg(4326):
        raise ValueError("Expected EPSG:4326 source; reproject explicitly before cleaning")
    if not graph.number_of_nodes() or not graph.number_of_edges():
        raise ValueError("Empty graph")
    cleaned = nx.MultiDiGraph()
    cleaned.graph.update({k: v for k, v in graph.graph.items() if isinstance(v, (str, int, float, bool))})
    cleaned.graph.update(crs="EPSG:4326", cleaning_version=CLEANING_VERSION,
                         topology_policy="no node merges, no resimplification, retain all components")
    events, types = [], Counter()
    coords = {}
    for node, data in graph.nodes(data=True):
        lon, lat = _number(data.get("x")), _number(data.get("y"))
        if lon is None or lat is None or not -180 <= lon <= 180 or not -90 <= lat <= 90:
            raise ValueError(f"Invalid node coordinate: {node}")
        attrs = {k: v for k, v in data.items() if isinstance(v, (str, int, float, bool))}
        attrs.update(x=lon, y=lat)
        if "street_count" in attrs:
            # Source street_count can describe a different pre-filter network.
            attrs["street_count_raw"] = str(attrs.pop("street_count"))
        cleaned.add_node(node, **attrs)
        coords[node] = (lon, lat)
    reciprocal_waiting, physical = {}, nx.MultiGraph()
    physical.graph.update(cleaned.graph)
    physical.graph["representation"] = "physical streets; conservative reciprocal pairing"
    physical.add_nodes_from(cleaned.nodes(data=True))
    counts = Counter()
    for u, v, key, data in graph.edges(keys=True, data=True):
        edge_id = f"{u}|{v}|{key}"
        attrs = {k: v for k, v in data.items() if isinstance(v, (str, int, float, bool))}
        has_geometry = bool(data.get("geometry"))
        line = from_wkt(str(data["geometry"])) if has_geometry else LineString([coords[u], coords[v]])
        if line.geom_type != "LineString" or line.is_empty:
            raise ValueError(f"Invalid/non-LineString geometry: {edge_id}")
        if not np.isfinite(np.asarray(line.coords)).all():
            raise ValueError(f"Non-finite edge geometry: {edge_id}")
        if any(not (-180 <= x <= 180 and -90 <= y <= 90) for x, y in line.coords):
            raise ValueError(f"Edge geometry outside EPSG:4326 limits: {edge_id}")
        if not has_geometry:
            counts["straight_geometry_added"] += 1
        # Orient coordinate order without adding/removing connections.
        def distance(a, b):
            return abs(GEOD.inv(*a, *b)[2])
        forward = distance(line.coords[0], coords[u]) + distance(line.coords[-1], coords[v])
        backward = distance(line.coords[-1], coords[u]) + distance(line.coords[0], coords[v])
        if backward + .01 < forward:
            line = LineString(list(line.coords)[::-1])
            counts["geometry_reversed"] += 1
        endpoint_error = min(forward, backward)
        if endpoint_error > 50:
            events.append(dict(kind="edge", entity=edge_id, action="review", reason="geometry endpoints >50 m from graph endpoints", value=endpoint_error))
            counts["endpoint_mismatch"] += 1
        geometry_length = float(GEOD.geometry_length(line))
        length = _number(data.get("length"))
        if length is None or length <= 0:
            if geometry_length <= 0 or not has_geometry:
                raise ValueError(f"Cannot establish positive observed edge length: {edge_id}")
            events.append(dict(kind="edge", entity=edge_id, action="derive", reason="missing/invalid length from observed geometry", original=str(data.get("length", "")), value=geometry_length))
            attrs["length_raw"] = str(data.get("length", ""))
            length = geometry_length
            counts["length_derived"] += 1
        if has_geometry and not math.isclose(length, geometry_length, rel_tol=.05, abs_tol=5):
            counts["length_geometry_disagreement"] += 1
            events.append(dict(kind="edge", entity=edge_id, action="review", reason="length/geometry disagreement >5% +5 m", value=length, geometry_length=geometry_length))
        attrs.update(length=length, geometry=line.wkt,
                     geometry_method="source" if has_geometry else "straight_line_approximation",
                     geometry_length_m=geometry_length)
        for tag in ["highway", "osmid"]:
            attrs[tag + "_values"] = json.dumps(tag_values(data.get(tag)))
        highway = tag_values(data.get("highway"))
        types.update(highway or ["missing"])
        for tag, speed in [("lanes", False), ("maxspeed", True)]:
            parsed, unparsed = numeric_tag(data.get(tag), speed)
            attrs[tag + "_raw"] = str(data.get(tag, ""))
            attrs[tag + ("_kmh_values" if speed else "_values")] = json.dumps(parsed)
            attrs[tag + "_fully_known"] = bool(parsed and not unparsed)
            attrs[tag + "_unparsed"] = json.dumps(unparsed)
            counts[tag + "_known"] += int(bool(parsed and not unparsed))
            if unparsed:
                counts[tag + "_unparsed"] += 1
        oneway = parse_boolean(data.get("oneway"))
        attrs["oneway_raw"] = str(data.get("oneway", ""))
        attrs["oneway"] = oneway if oneway is not None else "unknown"
        counts["oneway_unknown"] += int(oneway is None)
        cleaned.add_edge(u, v, key=key, **attrs)
        # Recompute physical degree later; do not reuse stale source street_count.
        identity = (tuple(sorted((str(u), str(v)))), attrs["osmid_values"],
                    to_wkb(normalize(line), hex=True), round(length, 3))
        reverse_key = (identity, v, u)
        if u != v and reciprocal_waiting.get(reverse_key):
            pid = reciprocal_waiting[reverse_key].pop()
            pu, pv, pk = pid
            twin = physical[pu][pv][pk]
            twin["directed_members"] = json.dumps(json.loads(twin["directed_members"]) + [edge_id])
            twin["reciprocal_pair"] = True
            counts["reciprocal_pairs"] += 1
        else:
            attr_copy = dict(attrs, directed_members=json.dumps([edge_id]), reciprocal_pair=False)
            pkey = physical.add_edge(u, v, **attr_copy)
            if u != v:
                reciprocal_waiting.setdefault((identity, u, v), []).append((u, v, pkey))
    for node in cleaned:
        degree = int(physical.degree(node))
        cleaned.nodes[node]["physical_street_degree"] = degree
        physical.nodes[node]["physical_street_degree"] = degree
    components = sorted((len(c) for c in nx.weakly_connected_components(cleaned)), reverse=True)
    # A hull is an audit proxy, NEVER an extraction boundary.
    all_points = [point for _, _, data in physical.edges(data=True) for point in from_wkt(data["geometry"]).coords]
    lon = float(np.mean([xy[0] for xy in coords.values()]))
    lat = float(np.mean([xy[1] for xy in coords.values()]))
    local_crs = CRS.from_proj4(f"+proj=laea +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m")
    project = Transformer.from_crs(4326, local_crs, always_xy=True).transform
    hull_wgs84 = MultiPoint(all_points).convex_hull
    hull_area = float(transform(project, hull_wgs84).area / 1e6)
    known = sum(types.values())
    audit = dict(nodes=cleaned.number_of_nodes(), directed_edges=cleaned.number_of_edges(),
        physical_streets=physical.number_of_edges(), reciprocal_pairs=counts["reciprocal_pairs"],
        self_loops=nx.number_of_selfloops(cleaned), weak_components=len(components),
        component_sizes=components, isolated_nodes=len(list(nx.isolates(cleaned))),
        largest_weak_component_share=components[0] / len(cleaned),
        hull_area_km2=hull_area, area_method="road_geometry_convex_hull_proxy_not_extraction_boundary",
        area_crs=local_crs.to_string(),
        physical_length_km=sum(d["length"] for _, _, d in physical.edges(data=True)) / 1000,
        highway_tag_counts=dict(types), major_only=bool(known and set(types) <= MAJOR_ROADS),
        lanes_known_share=counts["lanes_known"] / cleaned.number_of_edges(),
        maxspeed_known_share=counts["maxspeed_known"] / cleaned.number_of_edges(),
        source_simplified=str(graph.graph.get("simplified", "unknown")),
        source_created_date=str(graph.graph.get("created_date", "unknown")),
        source_created_with=str(graph.graph.get("created_with", "unknown")),
        graph_bounds=[min(x[0] for x in coords.values()), min(x[1] for x in coords.values()),
                      max(x[0] for x in coords.values()), max(x[1] for x in coords.values())],
        counts=dict(counts), quality_status="review" if events or hull_area <= 0 else "structurally_valid",
        scope_note="Topology validity does not establish complete road coverage or exact label-boundary compatibility")
    cleaned.graph["area_method"] = audit["area_method"]
    physical.graph["area_method"] = audit["area_method"]
    return cleaned, physical, audit, events, hull_wgs84


def write_graph(path, graph):
    path = Path(path)
    temporary = path.with_suffix(".tmp.graphml")
    nx.write_graphml(graph, temporary)
    temporary.replace(path)


def prepare_graph_file(source_path, out):
    """Write a new self-contained clean copy; incomplete builds can be resumed."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source_hash = file_hash(source_path)
    if (out / "complete.json").exists():
        saved = json.loads((out / "complete.json").read_text())
        if saved["source_sha256"] != source_hash or saved["version"] != CLEANING_VERSION or saved["code_sha256"] != file_hash(Path(__file__)):
            raise ValueError("Stale graph build; preserve it and use a new build directory")
        for name, digest in saved["artifacts"].items():
            if file_hash(out / name) != digest:
                raise ValueError(f"Modified graph artifact: {name}")
        return json.loads((out / "audit.json").read_text())
    graph, physical, audit, events, hull = clean_graph(load_graph(source_path))
    write_graph(out / "directed.graphml", graph)
    write_graph(out / "physical.graphml", physical)
    write_json(out / "audit.json", audit)
    write_json(out / "edits_and_issues.json", dict(rules=CLEANING_VERSION, events=events,
        aggregate_geometry_edits=audit["counts"], policy="No node/edge removals in directed graph; topology preserved"))
    write_json(out / "footprint_proxy.geojson", {"type": "Feature", "properties": {
        "method": audit["area_method"], "area_km2": audit["hull_area_km2"]}, "geometry": mapping(hull)})
    names = ["directed.graphml", "physical.graphml", "audit.json", "edits_and_issues.json", "footprint_proxy.geojson"]
    write_json(out / "complete.json", dict(version=CLEANING_VERSION, code_sha256=file_hash(Path(__file__)),
        source_sha256=source_hash, artifacts={name: file_hash(out / name) for name in names}))
    return audit
