"""Deterministic, graph-only features. This module does not require PyTorch."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS
from pyproj.exceptions import CRSError

from .data import city_identity, file_hash, fingerprint, write_json
from .graph_cleaning import MAJOR_ROADS, tag_values

VERSION = "graph_features_v1"
ROAD_TYPES = ("motorway", "trunk", "primary", "secondary", "unknown")
NODE_FEATURES = ("in_degree", "out_degree", "incoming_length_mean_m", "outgoing_length_mean_m",
                 "has_no_incoming", "has_no_outgoing", *(f"incoming_{r}_count" for r in ROAD_TYPES))
GRAPH_FEATURES = ("nodes", "directed_edges", "directed_length_total_m", "length_mean_m", "length_std_m",
                  "in_degree_mean", "in_degree_std", "out_degree_mean", "out_degree_std",
                  *(f"{r}_edge_fraction" for r in ROAD_TYPES))


def schema():
    return dict(version=VERSION, node_features=list(NODE_FEATURES), graph_features=list(GRAPH_FEATURES),
        transform="log1p on every nonnegative node and graph feature, then training-only standardization",
        units="degree/counts: counts; lengths: metres; fractions/flags: unitless",
        direction="source-to-target messages; retain parallel edges and self-loops without adding reverse edges",
        lengths="directed arc lengths, including reciprocal arcs; not unique physical road length",
        road_types="_link merged with parent class; multi-class edges contribute equal fractions; missing tags are unknown",
        zero_lengths="mean length is zero for no incoming/outgoing edges, with explicit has_no_* flags",
        excluded="labels, identifiers, absolute coordinates, demographic and survey data; no metadata copied into X")


def code_hash():
    # Portable across Windows/Colab Git line endings.
    files = [Path(__file__), Path(__file__).with_name("graph_cleaning.py"), Path(__file__).with_name("data.py")]
    return fingerprint({p.name: p.read_text(encoding="utf-8") for p in files})


class GraphValidationError(ValueError):
    """A source graph is unusable; report this city as an exclusion."""


def graph_arrays(path):
    try:
        return _graph_arrays(path)
    except (ValueError, KeyError, TypeError, CRSError, nx.NetworkXError, ET.ParseError) as exc:
        raise GraphValidationError(str(exc)) from exc


def _graph_arrays(path):
    """Read one GraphML; node/edge ordering is independent of insertion order."""
    graph = nx.read_graphml(path, node_type=str, force_multigraph=True)
    if not graph.is_directed() or not graph.number_of_nodes() or not graph.number_of_edges():
        raise ValueError("Expected a nonempty directed road graph")
    if CRS.from_user_input(graph.graph.get("crs", "")) != CRS.from_epsg(4326):
        raise ValueError("Expected EPSG:4326; reproject the source explicitly")
    nodes = sorted(graph.nodes)
    coordinates = np.array([[float(graph.nodes[n][key]) for key in ("x", "y")] for n in nodes])
    if (not np.isfinite(coordinates).all() or (abs(coordinates[:, 0]) > 180).any()
            or (abs(coordinates[:, 1]) > 90).any()):
        raise ValueError("Invalid longitude/latitude coordinates")
    lookup = {node: i for i, node in enumerate(nodes)}
    edges = sorted(graph.edges(keys=True, data=True), key=lambda e: (e[0], e[1], str(e[2])))
    edge_index = np.array([(lookup[u], lookup[v]) for u, v, _, _ in edges], dtype=np.int64).T
    lengths, classes = [], []
    for _, _, _, attrs in edges:
        try:
            length = float(attrs.get("length", ""))
        except (TypeError, ValueError) as exc:
            raise ValueError("Missing/malformed edge length in metres") from exc
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Edge lengths must be finite and positive metres")
        tags = tag_values(attrs.get("highway"))
        if any(tag not in MAJOR_ROADS for tag in tags):
            raise ValueError(f"Non-main-road highway tag: {tags}")
        categories = {tag.removesuffix("_link") for tag in tags} or {"unknown"}
        classes.append([float(r in categories) / len(categories) for r in ROAD_TYPES])
        lengths.append(length)
    lengths, classes = np.array(lengths), np.array(classes)
    source, target = edge_index
    count = len(nodes)
    incoming = np.bincount(target, minlength=count)
    outgoing = np.bincount(source, minlength=count)
    in_mean = np.bincount(target, weights=lengths, minlength=count) / np.maximum(incoming, 1)
    out_mean = np.bincount(source, weights=lengths, minlength=count) / np.maximum(outgoing, 1)
    road_counts = np.zeros((count, len(ROAD_TYPES)))
    np.add.at(road_counts, target, classes)
    x = np.column_stack([incoming, outgoing, in_mean, out_mean, incoming == 0, outgoing == 0, road_counts])
    stats = np.array([count, len(edges), lengths.sum(), lengths.mean(), lengths.std(),
                      incoming.mean(), incoming.std(), outgoing.mean(), outgoing.std(), *classes.mean(axis=0)])
    if not np.isfinite(x).all() or not np.isfinite(stats).all():
        raise ValueError("Nonfinite graph-derived features")
    # Only these explicit arrays become model inputs; coordinates are discarded.
    return dict(x=np.log1p(x).astype(np.float32), edge_index=edge_index,
                stats=np.log1p(stats).astype(np.float32))


def align_manifest(root, prepared):
    """Check labels against prepared metadata by ID, even if CSV rows were reordered."""
    labels = pd.read_csv(Path(root) / "traffic_index.csv", keep_default_na=False)
    labels["city_id"] = labels.City.map(city_identity)
    if labels.city_id.duplicated().any() or prepared.city_id.duplicated().any():
        raise ValueError("Duplicate city IDs")
    if set(labels.city_id) != set(prepared.city_id):
        raise ValueError("Target and prepared city IDs differ; rerun data preparation after review")
    labels = labels.set_index("city_id").loc[prepared.city_id]
    if (not np.array_equal(labels.graph_file.to_numpy(), prepared.graph_path.to_numpy())
            or not np.array_equal(labels["Traffic Index"].astype(float).to_numpy(), prepared.traffic_index.to_numpy())):
        raise ValueError("Targets or graph paths disagree with the prepared manifest")
    columns = ["city_id", "city", "country", "graph_path", "graph_sha256", "traffic_index", "split_group"]
    result = prepared.loc[:, columns].copy().sort_values("city_id").reset_index(drop=True)
    if (not np.isfinite(result.traffic_index).all() or result.traffic_index.lt(0).any()
            or result.split_group.eq("").any() or result.graph_path.duplicated().any()):
        raise ValueError("Invalid targets/groups or repeated graph paths")
    return result


def cached_arrays(path, directory, city_id, expected_hash):
    """Cache only deterministic arrays, never learned scaling or targets."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if Path(city_id).name != city_id or city_id in {".", ".."}:
        raise ValueError("Unsafe city ID")
    tensor_path, meta_path = directory / f"{city_id}.npz", directory / f"{city_id}.json"
    expected = dict(city_id=city_id, graph_sha256=expected_hash, schema=schema(), code=code_hash(),
                    numpy=np.__version__, networkx=nx.__version__)
    if file_hash(path) != expected_hash:
        raise ValueError(f"Source graph changed: {city_id}")
    if tensor_path.exists() or meta_path.exists():
        if not tensor_path.exists() or not meta_path.exists():
            raise ValueError(f"Incomplete cache: {city_id}; use a fresh run")
        meta = json.loads(meta_path.read_text())
        if meta.get("config") != expected or meta.get("sha256") != file_hash(tensor_path):
            raise ValueError(f"Stale/modified cache: {city_id}; use a fresh run")
        with np.load(tensor_path, allow_pickle=False) as archive:
            return {name: archive[name] for name in ("x", "edge_index", "stats")}
    arrays = graph_arrays(path)
    temporary = tensor_path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(tensor_path)
    write_json(meta_path, dict(config=expected, sha256=file_hash(tensor_path)))
    return arrays
