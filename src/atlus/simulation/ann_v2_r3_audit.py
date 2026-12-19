"""Read-only R3 graph provenance checks. No held-out features or traffic labels."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh

from .ann_v2_bundle import sha
from .geometry import ROOT, table
from .graph_v2 import from_catalog
from .plan_inbound_v2 import REPORT, SPLIT, read

DATA = ROOT / "ann_inbound_r1"


def development():
    config = json.loads((REPORT / "ann_v2_r3_design.json").read_bytes())
    if (
        sha(DATA / "manifest.json") != config["sha256"]["manifest"]
        or sha(SPLIT) != config["sha256"]["registry"]
    ):
        raise ValueError("Unexpected R3 registry")
    rows = json.loads((DATA / "manifest.json").read_bytes())["rows"]
    if len(rows) != 102 or any(r["role"] != "development" for r in rows):
        raise ValueError("Unexpected development records")
    return rows


def compare_way(ways, way_id, u, v, one):
    """Compare only single OSM ways with unambiguous endpoint order and explicit tags."""
    if way_id not in ways:
        return "unresolved"
    nodes, tag = ways[way_id]
    if nodes.count(u) != 1 or nodes.count(v) != 1:
        return "unresolved"
    forward = nodes.index(u) < nodes.index(v)
    if tag in ("yes", "1", "true", "-1", "reverse"):
        ok = one and forward == (tag not in ("-1", "reverse"))
    elif tag in ("no", "false", "0"):
        ok = not one
    else:
        return "unresolved"
    return "agree" if ok else "conflict"


def way_records(path):
    if not path.exists():
        return {}
    ways = {}
    for _, elem in ET.iterparse(path):
        if elem.tag == "way":
            tags = {t.get("k"): t.get("v") for t in elem.findall("tag")}
            ways[elem.get("id")] = (
                tuple(n.get("ref") for n in elem.findall("nd")),
                tags.get("oneway"),
            )
        if elem.tag in ("way", "node", "relation"):
            elem.clear()
    return ways


def opposite_candidates(g):
    """Midpoint within 30 m of a distinct opposing single-direction link, same grade."""
    arcs = [a for a in g.arcs if len(g.roads[a.road].arcs) == 1]
    if not arcs:
        return 0
    lines = np.array(
        [sh.LineString(g.roads[a.road].points[:: (-1 if a.reverse else 1)]) for a in arcs]
    )
    levels = np.array([g.roads[a.road].level for a in arcs])
    mid = sh.line_interpolate_point(lines, 0.5, normalized=True)
    i, j = sh.STRtree(lines).query(mid, predicate="dwithin", distance=30)
    valid = (i != j) & (levels[i] == levels[j])
    i, j = i[valid], j[valid]

    def tangent(idx, offset):
        lo = np.maximum(0, offset - 5)
        hi = np.minimum(sh.length(lines[idx]), offset + 5)
        v = sh.get_coordinates(sh.line_interpolate_point(lines[idx], hi)) - sh.get_coordinates(
            sh.line_interpolate_point(lines[idx], lo)
        )
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    a = tangent(i, sh.length(lines[i]) / 2)
    b = tangent(j, sh.line_locate_point(lines[j], mid[i]))
    return len(np.unique(i[(a * b).sum(1) <= -np.cos(np.deg2rad(20))]))


def inspect(row, record, conflicts):
    city = record["city"]
    graph = from_catalog(row)
    if graph.digest != record["graph"] or sha(DATA / city / "x.npz") != record["x"]:
        raise ValueError("Graph mismatch " + city)
    with np.load(DATA / city / "x.npz") as f:
        if not np.array_equal(f["ends"], [(a.u, a.v) for a in graph.arcs]):
            raise ValueError("Arc mismatch " + city)
    aux = ROOT / "streets" / city / "roads.osm"
    ways = way_records(aux)
    root = ET.parse(Path("dataset") / row["graph_path"])
    keys = {k.get("id"): k.get("attr.name") for k in root.findall("{*}key")}

    def attrs(e):
        return {keys[a.get("key")]: a.text for a in e.findall("{*}data")}

    xml = root.find("{*}graph")
    meta = attrs(xml)
    pairs = set()
    bidirectional = []
    counts = Counter()
    for e in xml.findall("{*}edge"):
        u, v = e.get("source"), e.get("target")
        a = attrs(e)
        if u == v or a.get("access") in ("private", "no") or float(a["length"]) <= 0:
            counts["filtered"] += 1
            continue
        pairs.add((u, v))
        flag = a.get("oneway")
        if flag not in ("True", "False"):
            raise ValueError("Ambiguous direction in " + city)
        one = flag == "True"
        if not one:
            bidirectional.append((u, v))
        counts["one" if one else "two"] += 1
        if ways:
            wid = a.get("osmid")
            result = compare_way(ways, wid, u, v, one)
            counts[result] += 1
            if result == "conflict":
                conflicts.append(
                    dict(city=city, way=wid, u=u, v=v, source_flag=flag, snapshot_tag=ways[wid][1])
                )
    return dict(
        city=city,
        group=record["group"],
        scope=meta.get("road_scope"),
        tool=meta.get("created_with"),
        filtered=counts["filtered"],
        source_one=counts["one"],
        source_two=counts["two"],
        missing_reverse=sum((v, u) not in pairs for u, v in bidirectional),
        roads=len(graph.roads),
        arcs=len(graph.arcs),
        single=sum(len(r.arcs) == 1 for r in graph.roads),
        nearby_opposite=opposite_candidates(graph),
        snapshot=sha(aux) if ways else "",
        agree=counts["agree"],
        conflict=counts["conflict"],
        unresolved=counts["unresolved"],
    )


def main():
    rows = read(Path("dataset/processed/city_manifest.csv"))
    split = {r["city_id"]: r["role"] for r in read(SPLIT)}
    dev = {r["city"]: r for r in development()}
    if len(rows) != 342 or len(split) != 342 or {r["city_id"] for r in rows} != set(split):
        raise ValueError("Catalog mismatch")
    inventory, detail, conflicts = [], [], []
    for row in rows:
        name = row["city_id"]
        data = (Path("dataset") / row["graph_path"]).read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(data).hexdigest()
        if digest != row["graph_sha256"]:
            raise ValueError("Source changed " + name)
        inventory.append(
            dict(
                city=name,
                role=split[name],
                source_sha256=digest,
                development_check=int(name in dev),
            )
        )
        if name in dev:
            detail.append(inspect(row, dev[name], conflicts))
    if len(detail) != 102:
        raise ValueError("Incomplete development inventory")
    table(REPORT / "ann_v2_r3_sources.csv", inventory)
    table(REPORT / "ann_v2_r3_roads.csv", detail)
    target = REPORT / "ann_v2_r3_conflicts.csv"
    if conflicts:
        table(target, conflicts)
    else:
        target.write_text("city,way,u,v,source_flag,snapshot_tag\n", encoding="utf8")
    print("Verified", len(inventory), "source digests and", len(detail), "development graphs")
    print(
        {
            k: sum(r[k] for r in detail)
            for k in (
                "source_one",
                "source_two",
                "missing_reverse",
                "roads",
                "arcs",
                "single",
                "nearby_opposite",
                "agree",
                "conflict",
                "unresolved",
            )
        }
    )


if __name__ == "__main__":
    main()
