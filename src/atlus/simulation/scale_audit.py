"""Input-only inventory of the fixed 342-city catalog. Never reads SUMO outcomes."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import ast
import csv
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .ann_v2_r3_audit import compare_way, development, way_records
from .geometry import ROOT
from .graph_v2 import from_catalog
from .plan_inbound_v2 import REPORT, SPLIT, read

STREETS = ROOT / "streets"
MAJOR = {"motorway", "trunk", "primary", "secondary"}
MAJOR |= {x + "_link" for x in MAJOR}


def directed(n, edges, core):
    """Reachable ordered pairs among distinct core nodes via SCC condensation."""
    uv = np.asarray(edges, dtype=int).reshape(-1, 2)
    a = csr_matrix((np.ones(len(uv)), tuple(uv.T)), shape=(n, n))
    nw, w = connected_components(a, connection="weak")
    ns, s = connected_components(a, connection="strong")
    children = [set() for _ in range(ns)]
    parents = [set() for _ in range(ns)]
    for i, j in s[uv]:
        if i != j:
            children[i].add(j)
            parents[j].add(i)
    todo = [i for i in range(ns) if not children[i]]
    bits = [0] * ns
    for k, c in enumerate(s[core]):
        bits[c] |= 1 << k
    visited = 0
    while todo:
        j = todo.pop()
        visited += 1
        for i in parents[j]:
            bits[i] |= bits[j]
            children[i].remove(j)
            if not children[i]:
                todo.append(i)
    assert visited == ns
    reachable = sum(bits[c].bit_count() - 1 for c in s[core])
    return nw, ns, int(np.bincount(w).max()), int(np.bincount(s).max()), reachable


def spatial(g):
    xy = np.asarray(g.nodes)
    radius = np.abs(xy).max(1)
    core = radius <= 5000
    n = len(xy)
    uv = np.array([(a.u, a.v) for a in g.arcs])
    lines = np.array([sh.LineString(r.points) for r in g.roads])
    extent = np.abs(sh.bounds(lines)).max(1)
    inside = extent[[a.road for a in g.arcs]] <= 5000
    nw, ns, w, s, all_pairs = directed(n, uv, core)
    local_pairs = directed(n, uv[inside], core)[-1]
    nc = int(core.sum())
    pairs = nc * (nc - 1)
    if not 0 <= local_pairs <= all_pairs <= pairs or not pairs:
        raise ValueError("Invalid central support")
    grid = np.arange(-4875, 5000, 250)
    pts = sh.points(np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2))
    eligible = lines[[r.access for r in g.roads]]
    if not len(eligible):
        raise ValueError("No eligible endpoints")
    dist = sh.STRtree(eligible).query_nearest(pts, return_distance=True, all_matches=False)[1]
    assert len(dist) == 1600
    total = sh.length(lines).sum()
    inner = sh.length(sh.intersection(lines, sh.box(-5000, -5000, 5000, 5000))).sum()
    # A single incident neighbour near the crop edge is only a candidate truncation.
    degree = np.zeros(n, dtype=int)
    for u, v in {tuple(sorted(e)) for e in uv}:
        degree[u] += 1
        degree[v] += 1
    return dict(
        graph=g.digest,
        nodes=n,
        roads=len(g.roads),
        arcs=len(uv),
        single=sum(len(r.arcs) == 1 for r in g.roads),
        road_km=total / 1000,
        outside_length_share=1 - inner / total,
        core_nodes=nc,
        outside_nodes_share=1 - nc / n,
        min_extent_km=min(xy.max(0).min(), -xy.min(0).max()) / 1000,
        fringe_tips=int(np.sum((degree == 1) & (radius >= 9750))),
        weak=nw,
        strong=ns,
        largest_weak=w / n,
        largest_strong=s / n,
        core_pairs=pairs,
        reachable=all_pairs,
        inside_reachable=local_pairs,
        buffer_gain=all_pairs - local_pairs,
        buffer_gain_pp=100 * (all_pairs - local_pairs) / pairs,
        accessible_250=np.mean(dist <= 250),
        accessible_500=np.mean(dist <= 500),
    )


def indexed(path):
    records = read(Path(path))
    result = {r["city_id"]: r for r in records}
    if len(result) != 342 or len(records) != 342:
        raise ValueError(str(path))
    return result


def inspect(args):
    row, split, catalog, aux = args
    city = row["city_id"]
    path = Path("dataset") / row["graph_path"]
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != row["graph_sha256"]:
        raise ValueError("Digest mismatch " + city)
    doc = ET.fromstring(data)
    names = {k.get("id"): k.get("attr.name") for k in doc.findall("{*}key")}

    def attrs(e):
        return {names[d.get("key")]: d.text for d in e.findall("{*}data")}

    xml = doc.find("{*}graph")
    meta = attrs(xml)
    if xml.get("edgedefault") != "directed" or meta["crs"].lower() != "epsg:4326":
        raise ValueError(city)
    raw_nodes = len(xml.findall("{*}node"))
    edges = xml.findall("{*}edge")
    if (raw_nodes, len(edges)) != (int(row["nodes"]), int(row["edges"])):
        raise ValueError("Count mismatch " + city)
    snapshot = STREETS / city / "roads.osm"
    if snapshot.exists() != (aux["status"] == "extracted"):
        raise ValueError("Street inventory mismatch " + city)
    ways = way_records(snapshot)
    counts = Counter()
    conflicts = []
    pairs = set()
    reverse = []
    for edge in edges:
        u, v = edge.get("source"), edge.get("target")
        a = attrs(edge)
        if u == v or a.get("access") in ("private", "no") or float(a["length"]) <= 0:
            counts["filtered"] += 1
            continue
        flag = a.get("oneway")
        tags = a.get("highway", "")
        kinds = set(ast.literal_eval(tags)) if tags.startswith("[") else {tags}
        counts["nonmajor"] += int(not MAJOR.intersection(kinds))
        counts["mixed_class"] += int(bool(kinds - MAJOR) and bool(kinds & MAJOR))
        for key in ("maxspeed", "lanes", "geometry", "bridge"):
            counts[key] += int(bool(a.get(key)))
        pairs.add((u, v))
        if flag not in ("True", "False"):
            raise ValueError("Unresolved direction " + city)
        counts["one" if flag == "True" else "two"] += 1
        if flag == "False":
            reverse.append((u, v))
        if ways:
            wid = a.get("osmid")
            result = compare_way(ways, wid, u, v, flag == "True")
            counts[result] += 1
            if result == "conflict":
                conflicts.append(dict(city=city, way=wid, u=u, v=v, flag=flag, tag=ways[wid][1]))
    center = [float(meta["crop_centre_" + k]) for k in ["lon", "lat"]]
    diff = np.abs(np.subtract(center, [float(catalog[k]) for k in ["longitude", "latitude"]]))
    keys = (
        "filtered",
        "one",
        "two",
        "nonmajor",
        "mixed_class",
        "maxspeed",
        "lanes",
        "geometry",
        "bridge",
        "agree",
        "conflict",
        "unresolved",
    )
    result = dict(
        city=city,
        role=split["role"],
        group=split["group"],
        sha256=row["graph_sha256"],
        half_km=float(meta["crop_half_width_km"]),
        scope=meta["road_scope"],
        center_source=meta.get("crop_centre_source", ""),
        center_delta_deg=float(diff.max()),
        created=meta.get("created_date", ""),
        source_nodes=raw_nodes,
        source_edges=len(edges),
        missing_reverse=sum((v, u) not in pairs for u, v in reverse),
        extra_pairs=counts["one"] + counts["two"] - len(pairs),
        street=aux["status"],
        snapshot=aux.get("snapshot", ""),
        extract_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest() if ways else "",
        **{k: counts[k] for k in keys},
    )
    del doc, xml, edges, ways
    try:
        result.update(spatial(from_catalog(row)))
        result["compile_error"] = ""
    except ValueError as exc:
        result["compile_error"] = str(exc)
    return result, conflicts


def main(workers):
    manifest = indexed("dataset/processed/city_manifest.csv")
    split = indexed(SPLIT)
    catalog = indexed("dataset/city_catalog.csv")
    aux = json.loads((STREETS / "sources.json").read_bytes())
    if not manifest.keys() == split.keys() == aux.keys() or not manifest.keys() <= catalog.keys():
        raise ValueError("Different catalog keys")
    dev = {r["city"]: r["graph"] for r in development()}
    rows, issues = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [(manifest[c], split[c], catalog[c], aux[c]) for c in sorted(manifest)]
        for r, conflicts in pool.map(inspect, tasks):
            if r["city"] in dev and r.get("graph") != dev[r["city"]]:
                raise ValueError("Mismatched benchmark " + r["city"])
            r["r3"] = int(r["city"] in dev)
            rows.append(r)
            issues.extend(conflicts)
            if len(rows) % 40 == 0:
                print(len(rows), "of 342", flush=True)
    for filename, items, cols in [
        ("scale_audit.csv", rows, []),
        ("scale_direction_review.csv", issues, ["city", "way", "u", "v", "flag", "tag"]),
    ]:
        path = REPORT / filename
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=cols or list(dict.fromkeys(k for r in items for k in r))
            )
            writer.writeheader()
            writer.writerows(items)
        tmp.replace(path)
    print(
        "Audited",
        len(rows),
        Counter(r["compile_error"] for r in rows),
        len(issues),
        "direction flags",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    main(parser.parse_args().workers)
