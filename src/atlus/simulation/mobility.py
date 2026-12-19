"""All-city spatial demand proxy and directed road assignment. No Numbeo input."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

import networkx as nx
import numpy as np
from pyproj import Transformer
import rasterio
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from shapely.geometry import box, LineString, Point
from shapely.ops import unary_union
from shapely.wkt import loads

from atlus.data import file_hash, write_json
from .tiles import ROOT, KINDS, bounds, catalog, locate, tiles, address

PILOT = Path("dataset/outputs/mobility-data-pilot")


def normalize(value):
    s = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return " ".join(re.findall("[a-z0-9]+", s.lower()))


def table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distribute(distance, origins, attractions):
    """Probability per ordered node pair. One common 5 km decay scale."""
    weights = np.exp(-distance / 5000.0) * attractions[None, :]
    weights[distance <= 0] = 0
    sums = weights.sum(axis=1)
    if np.any(sums <= 0) or origins.sum() <= 0:
        raise ValueError("No reachable nonlocal destination")
    return weights * (origins / origins.sum() / sums)[:, None]


def route_flows(start, end, distance, parent, matrix):
    """Accumulate OD mass on the directed shortest path tree of each origin."""
    flows = defaultdict(float)
    for i, origin in enumerate(start):
        mass = np.zeros(distance.shape[1])
        mass[end] = matrix[i]
        for v in np.argsort(distance[i])[::-1]:
            if v != origin and mass[v] > 0:
                u = parent[i, v]
                if u < 0:
                    raise ValueError("Unreachable flow")
                flows[int(u), int(v)] += mass[v]
                mass[u] += mass[v]
    return flows


def raster_mass(kind, area, project, tree):
    footprint = box(*area)
    pieces, total, observed, valid = [], 0.0, 0, 0
    mass = np.zeros(tree.n)
    for tile in tiles(area):
        path = locate(kind, tile).resolve()
        with ZipFile(path) as z:
            (layer,) = [name for name in z.namelist() if name.lower().endswith(".tif")]
        with rasterio.open(f"zip://{path.as_posix()}!{layer}") as src:
            if src.crs.to_epsg() != 4326 or not np.allclose(src.res, 1 / 120):
                raise ValueError("Incorrect raster grid")
            part = footprint.intersection(box(*src.bounds))
            if part.area == 0:
                continue
            pieces.append(part)
            window = src.window(*part.bounds).round_offsets().round_lengths()
            # Include a one-pixel margin and then retain only native cell centres.
            window = rasterio.windows.Window(
                window.col_off - 1, window.row_off - 1, window.width + 3, window.height + 3
            )
            window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            data = src.read(1, window=window, masked=True).astype(float).filled(-1)
            yy, xx = np.indices(data.shape)
            lon, lat = src.window_transform(window) * (xx + 0.5, yy + 0.5)
            w, s, e, n = area
            inside = (lon >= w) & (lon < e) & (lat >= s) & (lat < n)
            observed += int(inside.sum())
            valid += int((inside & (data >= 0)).sum())
            use = inside & (data > 0)
            if not use.any():
                continue
            xy = np.column_stack(project.transform(lon[use], lat[use]))
            dist, idx = tree.query(xy)
            total += float(data[use].sum())
            good = dist <= 2000
            np.add.at(mass, idx[good], data[use][good])
    if footprint.difference(unary_union(pieces)).area > 1e-6 * footprint.area:
        raise ValueError("Tile gap")
    if not observed or (kind == "POP" and mass.sum() <= 0):
        raise ValueError("Zero snapped mass " + kind)
    return mass, total, valid / observed


def network(row):
    path = Path("dataset") / row["graph_path"]
    if file_hash(path) != row["graph_sha256"]:
        if (
            hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != row["graph_sha256"]
        ):
            raise ValueError("Graph fingerprint changed")
    g = nx.read_graphml(path)
    if not g.is_directed():
        raise ValueError("Expected directed graph")
    core = max(nx.strongly_connected_components(g), key=len)
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(core))
    for u, v, attrs in g.edges(data=True):
        if u in core and v in core and u != v:
            length = float(attrs["length"])
            if length <= 0:
                raise ValueError("Invalid length")
            if not graph.has_edge(u, v) or graph[u][v]["length"] > length:
                graph.add_edge(u, v, length=length, geometry=attrs.get("geometry"))
    w, s, e, n = bounds(row)
    project = Transformer.from_crs(
        4326, f"+proj=aeqd +lon_0={(w + e) / 2} +lat_0={(s + n) / 2} +datum=WGS84", always_xy=True
    )
    ll = np.array([(float(g.nodes[k]["x"]), float(g.nodes[k]["y"])) for k in graph])
    xy = np.column_stack(project.transform(*ll.T))
    return graph, project, cKDTree(xy), ll


def counter_candidates(graph, project, tree, stations, flows, uniform):
    """Nearest road geometry screen only. Group reciprocal directions."""
    if not stations:
        return []
    nodes = list(graph)
    index = {v: i for i, v in enumerate(nodes)}
    lines = {}
    for u, v, a in graph.edges(data=True):
        i, j = index[u], index[v]
        key = tuple(sorted((i, j)))
        if key in lines:
            continue
        if a["geometry"]:
            x, y = loads(a["geometry"]).xy
            lines[key] = LineString(np.column_stack(project.transform(x, y)))
        else:
            lines[key] = LineString(tree.data[[i, j]])
    results = []
    for station in stations:
        p = Point(*project.transform(float(station["longitude"]), float(station["latitude"])))
        dist, (i, j) = min((line.distance(p), k) for k, line in lines.items())
        results.append(
            dict(
                station=station["state_fips"] + "_" + station["station_id"],
                observed_daily=float(station["directional_daily_vehicles"]),
                distance_m=dist,
                u=nodes[i],
                v=nodes[j],
                modeled=flows.get((i, j), 0) + flows.get((j, i), 0),
                uniform=uniform.get((i, j), 0) + uniform.get((j, i), 0),
            )
        )
    return results


def assign(job):
    row, out, stations = job
    city_id = row["city_id"]
    folder = out / city_id
    folder.mkdir(exist_ok=True)
    graph, project, tree, ll = network(row)
    pop, residents, pop_valid = raster_mass("POP", bounds(row), project, tree)
    built, surface, built_valid = raster_mass("BUILT_S_NRES", bounds(row), project, tree)
    ids = np.asarray(list(graph))
    # A zero NRES layer cannot identify destinations. Preserve this as a separate stratum.
    fallback = np.count_nonzero(built) < 2
    attraction = pop if fallback else built
    start, end = np.flatnonzero(pop), np.flatnonzero(attraction)
    if min(len(start), len(end)) < 2:
        raise ValueError("Insufficient spatial support")
    adj = nx.to_scipy_sparse_array(graph, weight="length", format="csr")
    adj.indices = adj.indices.astype(np.int32)
    adj.indptr = adj.indptr.astype(np.int32)
    distance, parent = dijkstra(adj, directed=True, indices=start, return_predecessors=True)
    km = distance[:, end] / 1000.0
    matrix = distribute(distance[:, end], pop[start], attraction[end])
    control = distribute(distance[:, end], np.ones(len(start)), np.ones(len(end)))
    flows = route_flows(start, end, distance, parent, matrix)
    uniform = route_flows(start, end, distance, parent, control)
    edges = np.array([(i, j) for i, j in sorted(flows)], dtype=np.int32)
    load = np.array([flows[tuple(e)] for e in edges])
    edge_lengths = np.array([graph[ids[i]][ids[j]]["length"] for i, j in edges])
    mean = float((km * matrix).sum())
    if not np.isclose(matrix.sum(), 1) or not np.isclose(load @ edge_lengths / 1000, mean):
        raise ValueError("Assignment conservation failed")
    np.savez_compressed(
        folder / "demand.npz",
        nodes=ids,
        lonlat=ll,
        origins=start,
        destinations=end,
        probabilities=matrix,
        directed_edges=edges,
        trip_fraction=load,
        lengths_m=edge_lengths,
    )
    counts = counter_candidates(graph, project, tree, stations, flows, uniform)
    coverage = dict(
        city_id=city_id,
        city=row["city"],
        country=row["country"],
        split_group=row["split_group"],
        graph_sha256=row["graph_sha256"],
        core_nodes=len(ids),
        node_share=len(ids) / int(row["nodes"]),
        pop_in_bounds=residents,
        population_share=float(pop.sum() / residents),
        nonres_m2=surface,
        attraction_share=float(built.sum() / surface) if surface else None,
        destination_basis="population_fallback" if fallback else "nonresidential",
        pop_valid=pop_valid,
        nonres_valid=built_valid,
        origins=len(start),
        destinations=len(end),
        pairs=int((matrix > 0).sum()),
        mean_km=mean,
        uniform_mean_km=float((km * control).sum()),
        road_km=float(adj.sum() / 1000),
        busiest_share=float(load.max()),
        artifact_sha256=file_hash(folder / "demand.npz"),
    )
    write_json(folder / "complete.json", dict(coverage=coverage, stations=counts))
    return city_id


def observed(rows):
    """Exact name, country and geographic proximity. No manual nearest-name replacements."""
    data = html.unescape((PILOT / "ranking").read_text(encoding="utf8"))
    ranking = json.JSONDecoder().raw_decode(data.split('"rankingData":[0,', 1)[1])[0]
    names = {
        "united states of america": "united states",
        "the netherlands": "netherlands",
        "czechia": "czech republic",
        "turkiye": "turkey",
        "hong kong": "hong kong china",
    }
    coords = {}
    for obj in re.findall(r'\{[^{}]*"liveApiRegionId"[^{}]*\}', data):
        fields = json.loads(obj)
        if all(k in fields for k in ("key", "lat", "lon", "country")):
            coords[fields["key"][1], fields["country"][1]] = (fields["lon"][1], fields["lat"][1])
    by_name = defaultdict(dict)
    for mode in ("center", "metro"):
        for _, item in ranking[mode][1]:
            key = item["key"][1], item["country"][1]
            if key not in coords:
                continue
            country = normalize(item["countryName"][1])
            place = normalize(item["name"][1].split(",")[0]), names.get(country, country)
            by_name[place].setdefault(key, {})[mode] = item
    matched = {}
    for r in rows:
        w, s, e, n = bounds(r)
        pool = by_name[normalize(r["city"]), normalize(r["country"])]
        options = [k for k in pool if w <= coords[k][0] <= e and s <= coords[k][1] <= n]
        if len(options) == 1:
            k = options[0]
            item = pool[k]
            matched[r["city_id"]] = dict(
                tomtom_key=k[0],
                **{
                    f"{mode}_{field}": item[mode][name][1]
                    for mode in ("center", "metro")
                    for field, name in [("speed", "v"), ("congestion", "c")]
                },
            )
    used = [v["tomtom_key"] for v in matched.values()]
    return {k: v for k, v in matched.items() if used.count(v["tomtom_key"]) == 1}


def station_inputs(rows):
    with (PILOT / "measured_traffic/stations.csv").open() as f:
        stations = list(csv.DictReader(f))

    def candidates(r):
        w, s, e, n = bounds(r)
        return [
            i
            for i in stations
            if r["country"] == "United States"
            and w < float(i["longitude"]) < e
            and s < float(i["latitude"]) < n
        ]

    return {r["city_id"]: candidates(r) for r in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rows = catalog()
    stations = station_inputs(rows)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ready = [
        (r, out, stations[r["city_id"]])
        for r in rows
        if not (out / r["city_id"] / "complete.json").exists()
        and all(locate(k, t).exists() for k in KINDS for t in tiles(bounds(r)))
    ]
    print(len(ready), "cities to process", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [(r["city_id"], pool.submit(assign, (r, o, obs))) for r, o, obs in ready]
        for city, task in tasks:
            try:
                task.result()
            except Exception as e:
                print(city, repr(e), flush=True)
    print("Complete", len(list(out.glob("*/complete.json"))), "of", len(rows))


if __name__ == "__main__":
    main()
