"""Development-only direction and detour checks on matched road classes."""

from collections import Counter
from pathlib import Path
import numpy as np
import osmium
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from .scale_audit import indexed, MAJOR, REPORT, read
from .geometry import table
from .scale_streets import EXTRA
from .graph_v2 import from_catalog
from .ann_v2_r3_audit import opposite_candidates
from .r4_simulation import sha


def direction(tags):
    value = tags.get("oneway", "").lower()
    if value in ("1", "yes", "true"):
        return "forward"
    if value in ("-1", "reverse"):
        return "reverse"
    if value in ("no", "0", "false"):
        return "both"
    if value:
        return "unknown"
    if tags.get("junction") == "roundabout" or tags.get("highway") == "motorway":
        return "inferred"
    return "default"


def detour(points, edges, km):
    """Uniform anchors in central 80%, nearest vertex within 500 m. Node paths only."""
    from scipy.spatial import cKDTree

    xy = np.asarray(points)
    rng = np.random.default_rng(4841)
    anchors = rng.uniform(-0.4 * km * 1000, 0.4 * km * 1000, (128, 2))
    dist, ids = cKDTree(xy).query(anchors)
    ids = np.unique(ids[dist <= 500])
    if not len(ids):
        raise ValueError("No accessible nodes")
    weights = {}
    for u, v, w in edges:
        weights[u, v] = min(weights.get((u, v), np.inf), w)
    mat = csr_matrix((list(weights.values()), tuple(zip(*weights))), shape=(len(xy), len(xy)))
    direct = np.linalg.norm(xy[ids, None] - xy[ids], axis=2)
    ok = (direct >= 1000) & (direct <= 5000)
    lengths = dijkstra(mat, indices=ids)[:, ids]
    valid = ok & np.isfinite(lengths)
    if not valid.any():
        raise ValueError("No comparable OD pairs")
    return dict(
        anchors=int((dist <= 500).sum()),
        pairs=int(ok.sum()),
        reachable=float(valid.sum() / ok.sum()),
        detour=float(np.median(lengths[valid] / direct[valid])),
    )


def graph_stats(g, km):
    return detour(g.nodes, ((a.u, a.v, g.roads[a.road].length) for a in g.arcs), km)


def streets(path, center):
    scale = np.array([111320 * np.cos(np.deg2rad(center[1])), 111320])
    lengths = [Counter(), Counter()]
    data = [({}, [], []), ({}, [], [])]
    ways = osmium.FileProcessor(str(path)).with_locations("sparse_mem_array")
    for w in ways.with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)):
        tags = w.tags
        highway = tags.get("highway")
        if highway not in MAJOR | EXTRA or any(
            tags.get(k) in ("no", "private")
            for k in ("access", "vehicle", "motor_vehicle", "motorcar")
        ):
            continue
        kind = direction(tags)
        nodes = [(n.ref, n.lon, n.lat) for n in w.nodes]
        if len(nodes) < 2:
            continue
        xy = (np.array([p[1:] for p in nodes]) - center) * scale
        valid = np.abs(xy).max(axis=1) <= 10000
        for i in np.flatnonzero(valid[:-1] & valid[1:]):
            distance = float(np.linalg.norm(xy[i + 1] - xy[i]))
            if not distance:
                continue
            for scope in (0, 1) if highway in MAJOR else (1,):
                lengths[scope][kind] += distance
                if kind == "unknown":
                    continue
                ids, points, edges = data[scope]
                for j in (i, i + 1):
                    if nodes[j][0] not in ids:
                        ids[nodes[j][0]] = len(points)
                        points.append(xy[j])
                u, v = (ids[nodes[j][0]] for j in (i, i + 1))
                if kind != "reverse":
                    edges.append((u, v, distance))
                if kind in ("both", "default", "reverse"):
                    edges.append((v, u, distance))
    for c, (_, points, edges) in zip(lengths, data):
        total = sum(c.values())
        explicit = (c["forward"] + c["reverse"]) / total
        yield dict(
            km=total / 1000,
            explicit=explicit,
            one_way=explicit + c["inferred"] / total,
            unknown=c["unknown"] / total,
            default=c["default"] / total,
            **detour(points, edges, 20),
        )


def main():
    catalog = indexed("dataset/city_catalog.csv")
    manifest = indexed("dataset/processed/city_manifest.csv")
    source = {r["city"]: r for r in read(REPORT / "r4_sources.csv")}
    extracts = read(REPORT / "r4_extracts.csv")
    blocked = {
        x["sha256"]
        for x in extracts
        if source[x["city"]]["role"] != "development" or int(source[x["city"]]["quarantine_group"])
    }
    seen = set()
    rows = []
    for x in sorted(extracts, key=lambda x: x["city"]):
        city = x["city"]
        if x["sha256"] in blocked | seen:
            continue
        seen.add(x["sha256"])
        path = Path(x["path"])
        if sha(path) != x["sha256"]:
            raise ValueError(city)
        g = from_catalog(manifest[city])
        one = [r for r in g.roads if len(r.arcs) == 1]
        info = dict(
            city=city,
            extract=x["sha256"],
            catalog_single=len(one) / len(g.roads),
            catalog_length=sum(r.length for r in one) / sum(r.length for r in g.roads),
            opposite_candidates=opposite_candidates(g) / max(len(one), 1),
        )
        center = np.array([float(catalog[city][k]) for k in ("longitude", "latitude")])
        for scope, stats in zip(("major", "inclusive"), streets(path, center), strict=True):
            rows.append(dict(**info, scope=scope, **stats))
        print(city, flush=True)
    table(REPORT / "r4_3e_streets.csv", rows)


if __name__ == "__main__":
    main()
