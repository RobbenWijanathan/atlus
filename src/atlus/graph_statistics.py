"""Explicit, target-free road statistics. No PyTorch or PyG dependency."""

import importlib.metadata
import json
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer
from pyproj.exceptions import CRSError
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint
from shapely.errors import GEOSException

from .data import file_hash, fingerprint, write_json
from .graph_cleaning import GEOD, MAJOR_ROADS, clean_graph, load_graph, parse_boolean, tag_values
from .graph_data import GraphValidationError

VERSION = "engineered_road_statistics_v1"
# name, unit, representation, definition, group, log1p
SPECS = [
    ("node_count", "count", "directed", "All source topology nodes, not assumed to be junctions", "size", True),
    ("junction_count", "count", "physical", "Nodes with physical multigraph degree >=3; loops contribute two", "size", True),
    ("physical_segment_count", "count", "physical", "Segments after conservative one-to-one reciprocal pairing", "size", True),
    ("physical_length_km", "km", "physical", "Sum of segment length_m /1000", "size", True),
    ("covered_node_hull_area_km2", "km2", "projected nodes", "Node convex-hull area in local equal-area projection /1e6", "size", True),
    ("junction_density_per_km2", "count/km2", "physical", "junction_count / covered_node_hull_area_km2", "size", True),
    ("road_density_km_per_km2", "km/km2", "physical", "physical_length_km / covered_node_hull_area_km2", "size", True),
    ("degree_mean", "count", "physical", "Mean physical multigraph degree", "connectivity", True),
    ("degree_std", "count", "physical", "Population SD of physical degree", "connectivity", True),
    ("dead_end_fraction", "fraction", "physical", "Fraction of nodes with degree 1; includes crop effects", "connectivity", False),
    ("three_way_fraction", "fraction", "physical", "Fraction of all nodes with degree 3", "connectivity", False),
    ("four_plus_fraction", "fraction", "physical", "Fraction of all nodes with degree >=4", "connectivity", False),
    ("weak_component_count", "count", "directed", "Number of weak components, including isolates", "connectivity", True),
    ("largest_weak_fraction", "fraction", "directed", "Largest weak component nodes / all nodes", "connectivity", False),
    ("strong_component_count", "count", "directed", "Number of strongly connected components", "connectivity", True),
    ("largest_strong_fraction", "fraction", "directed", "Largest strong component nodes / all nodes", "connectivity", False),
    ("topology_bridge_fraction", "fraction", "simple undirected", "Bridge edges / simple non-loop edges; not a physical-road closure model", "connectivity", False),
    ("segment_length_mean_m", "m", "physical", "Mean observed segment length", "geometry", True),
    ("segment_length_median_m", "m", "physical", "Median observed segment length", "geometry", True),
    ("segment_length_p90_m", "m", "physical", "90th percentile observed segment length", "geometry", True),
    ("segment_length_cv", "ratio", "physical", "Population SD / mean segment length", "geometry", True),
    ("nearest_junction_mean_m", "m", "projected junction nodes", "Mean nearest distinct-node distance; requires >=2 junctions", "geometry", True),
    ("nearest_junction_median_m", "m", "projected junction nodes", "Median nearest distinct-node distance", "geometry", True),
    ("nearest_junction_p90_m", "m", "projected junction nodes", "90th percentile nearest distinct-node distance", "geometry", True),
    ("circuity_mean", "ratio", "physical", "Mean source length / geodesic endpoint distance; exclude coincident endpoints", "geometry", True),
    ("circuity_p90", "ratio", "physical", "90th percentile circuity; no clipping of ratios below one", "geometry", True),
    ("orientation_entropy", "nats", "physical", "Length-weighted entropy of endpoint bearings modulo 180, 18 bins", "geometry", False),
    ("sampled_in_closeness_mean", "1/m", "routing directed", "Mean WF-style landmark closeness: reachable_fraction * reached/sum_distance", "accessibility", True),
    ("sampled_in_closeness_p90", "1/m", "routing directed", "90th percentile landmark closeness", "accessibility", True),
    ("sampled_in_harmonic_mean", "1/m", "routing directed", "Mean sum(1/distance) / eligible sampled sources; unreachable contributes zero", "accessibility", True),
    ("sampled_in_harmonic_p90", "1/m", "routing directed", "90th percentile landmark harmonic accessibility", "accessibility", True),
    ("sampled_in_reachability_mean", "fraction", "routing directed", "Mean reached sampled sources / eligible sampled sources; self excluded", "accessibility", False),
    ("sampled_reachable_path_mean_m", "m", "routing directed", "Mean distance among reachable sampled-source/target pairs only", "accessibility", True),
    ("sampled_reachable_path_p90_m", "m", "routing directed", "90th percentile reachable sampled path distance; unreachable reported separately", "accessibility", True),
    ("sampled_betweenness_mean", "fraction", "routing directed", "Mean NetworkX normalized length-weighted sampled betweenness", "accessibility", False),
    ("sampled_betweenness_p90", "fraction", "routing directed", "90th percentile sampled betweenness", "accessibility", False),
    ("sampled_betweenness_max", "fraction", "routing directed", "Maximum sampled betweenness", "accessibility", False),
    ("average_clustering", "fraction", "simple undirected", "Average triangle clustering, including zero-degree nodes", "local_structure", False),
    ("transitivity", "fraction", "simple undirected", "Three times triangles / connected triples; zero if no triples", "local_structure", False),
    ("cycle_rank_per_node", "ratio", "simple undirected", "(edges - nodes + components) / nodes", "local_structure", True),
    *[(f"{road}_length_fraction", "fraction", "physical", f"Fraction of physical length allocated to {road}; links merged; mixed classes split equally", "hierarchy", False)
      for road in ("motorway", "trunk", "primary", "secondary", "unknown")],
    ("oneway_known_fraction", "fraction", "physical", "Fraction of segments with consistent known oneway tags among directed members", "hierarchy", False),
    ("oneway_fraction", "fraction", "physical", "Fraction oneway among segments with known tags; missing if none known", "hierarchy", False),
]
FEATURE_NAMES = tuple(row[0] for row in SPECS)
LOG_FEATURES = tuple(row[0] for row in SPECS if row[5])


def feature_schema():
    return dict(version=VERSION, order=list(FEATURE_NAMES), features=[
        dict(name=n, units=u, representation=r, definition=d, group=g, transform="log1p" if log else "identity",
             approximation="seeded landmarks" if n.startswith("sampled_") else "exact for the stated representation",
             missing="Undefined/nonfinite -> missing with a fixed indicator; training-fold median, or zero if all training values missing")
        for n, u, r, d, g, log in SPECS],
        limitations=["Hull area is a coverage proxy, not an urban boundary; densities refer only to supplied main roads.",
            "Junctions are existing topology nodes, without intersection consolidation; geometry crossings create no connections.",
            "Crop edges can create dead ends; source coverage and traffic-label boundaries differ.",
            "Triangle clustering can be low in well-connected rectangular grids.",
            "Centrality and road density are structural proxies, not observed demand or capacity.",
            "Routing uses the shortest parallel arc per ordered pair; physical-road statistics retain genuine parallel segments."])


def extraction_versions():
    return {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "networkx", "scipy", "shapely", "pyproj")}


def extraction_code_hash():
    return fingerprint({name: Path(__file__).with_name(name).read_text(encoding="utf-8")
                        for name in ("graph_statistics.py", "graph_cleaning.py", "data.py")})


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return (float(values.mean()), float(np.median(values)), float(np.quantile(values, .9))) if len(values) else (np.nan,) * 3


def routing_graph(directed):
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(directed))
    for u, v, data in directed.edges(data=True):
        length = data["length"]
        if u != v and (not graph.has_edge(u, v) or length < graph[u][v]["length"]):
            graph.add_edge(u, v, length=length)
    return graph


def accessibility(graph, samples, seed):
    nodes = list(graph)
    count = min(samples, len(nodes))
    sources = random.Random(seed).sample(nodes, count)
    indices = {node: i for i, node in enumerate(nodes)}
    reached, total, harmonic = (np.zeros(len(nodes)) for _ in range(3))
    eligible = np.full(len(nodes), count, dtype=float)
    eligible[[indices[n] for n in sources]] -= 1
    paths = []  # Bounded by samples * nodes; no all-pairs matrix is retained.
    for source in sources:
        for target, distance in nx.single_source_dijkstra_path_length(graph, source, weight="length").items():
            if target != source:
                i = indices[target]
                reached[i] += 1
                total[i] += distance
                harmonic[i] += 1 / distance
                paths.append(distance)
    reach_fraction = np.divide(reached, eligible, out=np.full(len(nodes), np.nan), where=eligible > 0)
    close = reach_fraction * np.divide(reached, total, out=np.zeros(len(nodes)), where=total > 0)
    harmonic = np.divide(harmonic, eligible, out=np.full(len(nodes), np.nan), where=eligible > 0)
    between = list(nx.betweenness_centrality(graph, k=count, normalized=True, weight="length", seed=seed).values())
    return dict(sampled_in_closeness_mean=summarize(close)[0], sampled_in_closeness_p90=summarize(close)[2],
        sampled_in_harmonic_mean=summarize(harmonic)[0], sampled_in_harmonic_p90=summarize(harmonic)[2],
        sampled_in_reachability_mean=summarize(reach_fraction)[0], sampled_reachable_path_mean_m=summarize(paths)[0],
        sampled_reachable_path_p90_m=summarize(paths)[2], sampled_betweenness_mean=summarize(between)[0],
        sampled_betweenness_p90=summarize(between)[2], sampled_betweenness_max=float(max(between))), dict(
            source_nodes=sources, sample_count=count, seed=seed, reachable_sample_pairs=len(paths),
            eligible_sample_pairs=int(eligible.sum()),
            note="Sources sorted by node ID before seeded sampling; incoming distances; no labels used")


def extract_graph_features(path, samples=128, seed=42):
    """Read one city; return feature vector plus audit. Never write the source."""
    if not isinstance(samples, int) or samples < 1:
        raise ValueError("CENTRALITY_SAMPLES must be a positive integer")
    try:
        return _extract_graph_features(path, samples, seed)
    except (ValueError, KeyError, TypeError, CRSError, GEOSException, nx.NetworkXError) as exc:
        raise GraphValidationError(str(exc)) from exc


def _extract_graph_features(path, samples, seed):
    try:
        raw = load_graph(path)
        # Validate required observed lengths BEFORE clean_graph's optional derivation.
        ordered = nx.MultiDiGraph(**raw.graph)
        ordered.add_nodes_from((n, raw.nodes[n]) for n in sorted(raw))
        for u, v, key, data in sorted(raw.edges(keys=True, data=True), key=lambda e: (e[0], e[1], str(e[2]))):
            length = float(data.get("length", ""))
            if not np.isfinite(length) or length <= 0:
                raise ValueError("Missing/invalid observed edge length in metres")
            tags = tag_values(data.get("highway"))
            if any(t not in MAJOR_ROADS for t in tags):
                raise ValueError(f"Non-main-road tags: {tags}")
            ordered.add_edge(u, v, key=key, **data)
        directed, physical, audit, events, _ = clean_graph(ordered)
    except (ValueError, KeyError, TypeError, nx.NetworkXError) as exc:
        raise GraphValidationError(str(exc)) from exc
    nodes = list(directed)
    count = len(nodes)
    degree = np.array([physical.degree(n) for n in nodes])
    coords = np.array([(directed.nodes[n]["x"], directed.nodes[n]["y"]) for n in nodes])
    project = Transformer.from_crs(4326, audit["area_crs"], always_xy=True)
    xy = np.column_stack(project.transform(coords[:, 0], coords[:, 1]))
    area = float(MultiPoint(xy).convex_hull.area / 1e6)
    if area <= 1e-9:
        area = np.nan
    junctions = xy[degree >= 3]
    nearest = cKDTree(junctions).query(junctions, k=2)[0][:, 1] if len(junctions) >= 2 else []
    simple = nx.Graph(physical)
    simple.remove_edges_from(nx.selfloop_edges(simple))
    weak = [len(c) for c in nx.weakly_connected_components(directed)]
    strong = [len(c) for c in nx.strongly_connected_components(directed)]
    lengths, circuity, bearings, bearing_weights, known_oneway = [], [], [], [], []
    source_oneway = {f"{u}|{v}|{key}": parse_boolean(data.get("oneway"))
                     for u, v, key, data in ordered.edges(keys=True, data=True)}
    class_length = dict.fromkeys(("motorway", "trunk", "primary", "secondary", "unknown"), 0.0)
    for u, v, data in physical.edges(data=True):
        length = data["length"]
        lengths.append(length)
        tags = {tag.removesuffix("_link") for tag in tag_values(data.get("highway"))} or {"unknown"}
        for tag in tags:
            class_length[tag] += length / len(tags)
        angle, _, distance = GEOD.inv(directed.nodes[u]["x"], directed.nodes[u]["y"], directed.nodes[v]["x"], directed.nodes[v]["y"])
        if distance > 1e-6:
            circuity.append(length / distance)
            bearings.append(angle % 180)
            bearing_weights.append(length)
        # Pair members must agree on their source tag; absence is not false.
        members = json.loads(data["directed_members"])
        values = [source_oneway[member] for member in members]
        if None not in values and len(set(values)) == 1:
            known_oneway.append(values[0])
    lengths = np.array(lengths)
    bins = np.histogram(bearings, bins=np.linspace(0, 180, 19), weights=bearing_weights)[0]
    probabilities = bins[bins > 0] / bins.sum() if bins.sum() else np.array([])
    features = dict(node_count=count, junction_count=int((degree >= 3).sum()), physical_segment_count=len(lengths),
        physical_length_km=float(lengths.sum() / 1000), covered_node_hull_area_km2=area,
        junction_density_per_km2=float((degree >= 3).sum() / area), road_density_km_per_km2=float(lengths.sum() / 1000 / area),
        degree_mean=float(degree.mean()), degree_std=float(degree.std()), dead_end_fraction=float((degree == 1).mean()),
        three_way_fraction=float((degree == 3).mean()), four_plus_fraction=float((degree >= 4).mean()),
        weak_component_count=len(weak), largest_weak_fraction=max(weak) / count,
        strong_component_count=len(strong), largest_strong_fraction=max(strong) / count,
        topology_bridge_fraction=sum(1 for _ in nx.bridges(simple)) / simple.number_of_edges() if simple.number_of_edges() else np.nan,
        segment_length_mean_m=float(lengths.mean()), segment_length_median_m=float(np.median(lengths)),
        segment_length_p90_m=float(np.quantile(lengths, .9)), segment_length_cv=float(lengths.std() / lengths.mean()),
        nearest_junction_mean_m=summarize(nearest)[0], nearest_junction_median_m=summarize(nearest)[1],
        nearest_junction_p90_m=summarize(nearest)[2], circuity_mean=summarize(circuity)[0], circuity_p90=summarize(circuity)[2],
        orientation_entropy=float(-np.sum(probabilities * np.log(probabilities))) if len(probabilities) else np.nan,
        average_clustering=float(nx.average_clustering(simple)), transitivity=float(nx.transitivity(simple)),
        cycle_rank_per_node=(simple.number_of_edges() - count + nx.number_connected_components(simple)) / count,
        oneway_known_fraction=len(known_oneway) / len(lengths), oneway_fraction=float(np.mean(known_oneway)) if known_oneway else np.nan)
    features.update({f"{name}_length_fraction": value / lengths.sum() for name, value in class_length.items()})
    centrality, sampling = accessibility(routing_graph(directed), samples, seed)
    features.update(centrality)
    features = {name: float(features[name]) if np.isfinite(features[name]) else None for name in FEATURE_NAMES}
    audit.update(node_hull_area_km2=None if not np.isfinite(area) else area, sampling=sampling,
        projected_spacing_note="Local equal-area projection; geographic junction spacing approximates distances in metres",
        undefined_features=[name for name, value in features.items() if value is None],
        circuity_below_one=sum(v < 1 for v in circuity), geometry_review_events=events)
    return features, audit


def cached_features(path, cache_dir, city_id, graph_hash, samples=128, seed=42):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if Path(city_id).name != city_id or city_id in {".", ".."}:
        raise ValueError("Unsafe city ID")
    expected = dict(city_id=city_id, graph_sha256=graph_hash, samples=samples, seed=seed,
                    schema=feature_schema(), implementation=extraction_code_hash(), packages=extraction_versions())
    path, output, meta_path = Path(path), cache_dir / f"{city_id}.json", cache_dir / f"{city_id}.meta.json"
    if file_hash(path) != graph_hash:
        raise ValueError(f"Changed graph: {city_id}; review data before starting a new run")
    if output.exists() or meta_path.exists():
        if not output.exists() or not meta_path.exists():
            raise ValueError(f"Incomplete feature cache: {city_id}; use a fresh run")
        meta = json.loads(meta_path.read_text())
        if meta.get("config") != expected or meta.get("sha256") != file_hash(output):
            raise ValueError(f"Stale/modified feature cache: {city_id}; use a fresh run")
        result = json.loads(output.read_text())
        return result["features"], result["audit"]
    features, audit = extract_graph_features(path, samples, seed)
    write_json(output, dict(features=features, audit=audit))
    write_json(meta_path, dict(config=expected, sha256=file_hash(output)))
    return features, audit


def feature_matrix(table):
    """No identifiers/target/demographics can enter X implicitly."""
    if table.city_id.duplicated().any():
        raise ValueError("Duplicate feature city IDs")
    values = table.loc[:, FEATURE_NAMES].astype(float).copy()
    values.index = pd.Index(table.city_id, name="city_id")
    if np.isinf(values.to_numpy()).any():
        raise ValueError("Infinite features; undefined values must be missing")
    return values
