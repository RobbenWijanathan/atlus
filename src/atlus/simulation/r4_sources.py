"""Spatial candidates only. No traffic or population inputs."""

from collections import Counter
from pathlib import Path
import json
import sqlite3
import networkx as nx
from zipfile import ZipFile
import shapely as sh
from .geometry import table
from .scale_audit import REPORT, indexed
from .plan_inbound_v2 import read, SPLIT
from .streets import buffered

ROOT = Path("dataset/outputs")
INDEX = ROOT / "geofabrik-r4.json"


def regions():
    features = json.loads(INDEX.read_bytes())["features"]
    pairs = [
        (sh.make_valid(sh.geometry.shape(f["geometry"])), f["properties"]["urls"]["pbf"])
        for f in features
        if f.get("geometry") and "pbf" in f["properties"]["urls"]
    ]
    pairs.sort(key=lambda p: p[0].area)
    for geom, _ in pairs:
        sh.prepare(geom)
    return pairs


def boundaries():
    base = ROOT / "mobility-data-pilot"
    with ZipFile(base / "bounds_zip") as z:
        if (base / "boundaries.gpkg").read_bytes() != z.read(
            "ddl-urban-boundaries-global-v0.3.0.gpkg"
        ):
            raise ValueError("Boundary release mismatch")
    db = sqlite3.connect(f"file:{base}/boundaries.gpkg?mode=ro", uri=True)
    try:
        for key, name, data in db.execute("select id,name,geom from urban_boundaries"):
            if data[:4] != b"GP\x00\x03" or int.from_bytes(data[4:8], "little") != 4326:
                raise ValueError("Unexpected GeoPackage header")
            yield key, name, sh.from_wkb(data[40:])
    finally:
        db.close()


def main():
    areas = list(boundaries())
    tree = sh.STRtree([a[2] for a in areas])
    sources = regions()
    manifest = indexed("dataset/processed/city_manifest.csv")
    catalog = indexed("dataset/city_catalog.csv")
    conflicts = Counter((r["city"], r["way"]) for r in read(REPORT / "scale_direction_review.csv"))
    table(
        REPORT / "r4_direction.csv",
        [
            dict(
                city=c,
                way=w,
                arcs=n,
                decision="quarantine_direction_pending_version_and_way_order_check",
            )
            for (c, w), n in sorted(conflicts.items())
        ],
    )
    rows = []
    for row in read(REPORT / "scale_audit.csv"):
        city = row["city"]
        m, c = manifest[city], catalog[city]
        point = sh.Point(float(c["longitude"]), float(c["latitude"]))
        ids = tree.query(point, predicate="intersects")
        key, name, geom = areas[ids[0]] if len(ids) == 1 else ("", "", None)
        # Preserve the original study area even for cities near polygon edges.
        box = sh.box(*buffered(m))
        state = "missing" if not len(ids) else "ambiguous"
        if geom is not None:
            state = "candidate"
            if not geom.is_valid or float(row["center_delta_deg"]) > 1e-6:
                state = "review"
            box = sh.envelope(sh.union_all([box, geom.envelope]))
        url = next((url for region, url in sources if region.covers(box)), "")
        rows.append(
            dict(
                city=city,
                existing=row["street"],
                boundary=state,
                ddl_id=key,
                name=name,
                west=box.bounds[0],
                south=box.bounds[1],
                east=box.bounds[2],
                north=box.bounds[3],
                candidate=url,
                historical_probe=url.replace("-latest.", "-250101."),
            )
        )
    if len(set(r["city"] for r in rows)) != len(manifest) or len(rows) != 342:
        raise ValueError("Incomplete source inventory")
    # Retain original assignments for all historical work. Quarantine collisions
    # before any fresh outcome is used to assign a training or evaluation set.
    split = indexed(SPLIT)
    overlap = nx.Graph()
    for r in rows:
        group = split[r["city"]]["group"]
        overlap.add_node(group)
        if r["ddl_id"]:
            overlap.add_edge(group, "ddl:" + r["ddl_id"])
    for r in rows:
        group = split[r["city"]]["group"]
        members = sorted(
            g for g in nx.node_connected_component(overlap, group) if not g.startswith("ddl:")
        )
        r.update(
            original_group=group,
            role=split[r["city"]]["role"],
            r4_group=members[0],
            quarantine_group=int(len(members) > 1),
        )
    table(REPORT / "r4_sources.csv", rows)
    print(Counter(r["boundary"] for r in rows), Counter(bool(r["candidate"]) for r in rows))
    print(
        Counter(r["candidate"] for r in rows if r["existing"] == "no_local_archive").most_common(12)
    )


if __name__ == "__main__":
    main()
