"""Resumable, sequential full-drive collection from saved, qualified polygons.

No name-only geocoding and no pseudo-labels. Use a prepared dataset build.
"""

import argparse
import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from shapely.geometry import shape

from .data import file_hash, write_json
from .graph_cleaning import prepare_graph_file


def verify_saved(build):
    meta = json.loads((build / "dataset_complete.json").read_text())
    for name, digest in meta["files"].items():
        if file_hash(build / name) != digest:
            raise ValueError(f"Prepared dataset artifact changed: {name}")


def collect(build, limit=10, city_ids=None, all_ready=False, endpoint="https://overpass-api.de/api"):
    import osmnx as ox
    build = Path(build).resolve()
    verify_saved(build)
    if limit < 1:
        raise ValueError("limit must be positive")
    policy = json.loads((build / "collection_policy.json").read_text())
    queue = pd.read_csv(build / ("collection_queue.csv" if all_ready or city_ids else "pilot_queue.csv")).fillna("")
    if city_ids:
        if set(city_ids) - set(queue.city_id):
            raise ValueError("Requested city IDs are not in collection queue")
        queue = queue[queue.city_id.isin(city_ids)]
    ready = queue[queue.collection_status == "ready_for_download"].head(limit)
    out = build / "full_drive"
    out.mkdir(exist_ok=True)
    # All requests within this build use one fixed historical OSM timestamp.
    created = json.loads((build / "build.json").read_text())["created_utc"]
    snapshot = datetime.fromisoformat(created).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    config = dict(policy=policy, snapshot_utc=snapshot, endpoint=endpoint,
        osmnx_version=ox.__version__, collector_code=file_hash(Path(__file__)),
        note="GHSL boundary is a proxy; no new independently labeled cities generated")
    config_path = out / "collection_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Collector configuration changed. Use a separate prepared dataset build.")
    if not config_path.exists():
        write_json(config_path, config)
    ox.settings.use_cache = True
    ox.settings.cache_folder = out / "overpass_cache"
    ox.settings.requests_timeout = policy["overpass_timeout_seconds"]
    ox.settings.overpass_memory = policy["overpass_memory_bytes"]
    ox.settings.max_query_area_size = policy["max_query_area_km2"] * 1e6
    ox.settings.overpass_url = endpoint
    ox.settings.overpass_rate_limit = True
    ox.settings.http_user_agent = "AtlusAcademicDataset/2 (+https://github.com/RobbenWijanathan/atlus)"
    ox.settings.overpass_settings = '[out:json][timeout:{timeout}]{maxsize}[date:"' + snapshot + '"]'
    ox.settings.useful_tags_way = sorted(set(ox.settings.useful_tags_way) | {"lanes", "maxspeed", "oneway", "bridge", "tunnel", "layer", "junction", "access"})
    rows = []
    try:
        socket.getaddrinfo(urlparse(endpoint).hostname, 443)
        network_error = None
    except OSError as exc:
        network_error = str(exc)
    for row in ready.itertuples():
        city_dir = out / row.city_id
        city_dir.mkdir(exist_ok=True)
        boundary_path = build / row.boundary_path
        if file_hash(boundary_path) != row.boundary_sha256:
            raise ValueError(f"Boundary fingerprint changed: {row.city_id}")
        provenance = dict(city_id=row.city_id, ghsl_urban_centre_id=str(row.ghsl_urban_centre_id),
            boundary_sha256=row.boundary_sha256, boundary_path=row.boundary_path,
            snapshot_utc=snapshot, target_value=row.traffic_index, config=config)
        receipt = city_dir / "receipt.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["provenance"] != provenance:
                raise ValueError(f"Stale collected graph: {row.city_id}")
            for name, digest in saved["files"].items():
                if file_hash(city_dir / name) != digest:
                    raise ValueError(f"Modified collected graph: {row.city_id}/{name}")
            rows.append(dict(city_id=row.city_id, status="complete", reason="validated existing download"))
            continue
        if network_error:
            rows.append(dict(city_id=row.city_id, status="blocked_network", reason=network_error))
            print(row.city_id, "blocked: OSM endpoint DNS unavailable", flush=True)
            continue
        try:
            boundary = shape(json.loads(boundary_path.read_text())["geometry"])
            if boundary.is_empty or not boundary.is_valid or boundary.geom_type not in {"Polygon", "MultiPolygon"}:
                raise ValueError("Invalid saved boundary")
            print("Collecting full drivable network:", row.city_id, flush=True)
            raw = city_dir / "raw.graphml"
            raw_meta = city_dir / "raw_provenance.json"
            if raw_meta.exists():
                saved = json.loads(raw_meta.read_text())
                if saved["provenance"] != provenance or saved["sha256"] != file_hash(raw):
                    raise ValueError("Stale raw graph download; use new dataset build")
                graph = ox.load_graphml(raw)
            else:
                graph = ox.graph_from_polygon(boundary, network_type="drive", simplify=False,
                    retain_all=True, truncate_by_edge=False)
                temporary = city_dir / "raw.tmp.graphml"
                ox.save_graphml(graph, temporary)
                temporary.replace(raw)
                write_json(raw_meta, dict(provenance=provenance, sha256=file_hash(raw)))
            # Preserve raw shape vertices. Simplified copy retains rings/components.
            simplified = ox.simplification.simplify_graph(graph, remove_rings=False)
            simplified_path = city_dir / "simplified.graphml"
            temporary = city_dir / "simplified.tmp.graphml"
            ox.save_graphml(simplified, temporary)
            temporary.replace(simplified_path)
            audit = prepare_graph_file(simplified_path, city_dir / "cleaned")
            names = ["raw.graphml", "raw_provenance.json", "simplified.graphml"]
            names += [p.relative_to(city_dir).as_posix() for p in (city_dir / "cleaned").iterdir() if p.is_file()]
            write_json(receipt, dict(provenance=provenance, files={name: file_hash(city_dir / name) for name in names}, audit=audit))
            rows.append(dict(city_id=row.city_id, status="complete", reason="downloaded and cleaned"))
        except Exception as exc:
            rows.append(dict(city_id=row.city_id, status="failed", reason=f"{type(exc).__name__}: {exc}"))
            write_json(city_dir / "last_error.json", dict(error=str(exc), type=type(exc).__name__, provenance=provenance))
        pd.DataFrame(rows).to_csv(out / "last_attempt.csv", index=False)
    result = pd.DataFrame(rows, columns=["city_id", "status", "reason"])
    result.to_csv(out / "last_attempt.csv", index=False)
    complete = []
    for receipt in sorted(out.glob("*/receipt.json")):
        saved = json.loads(receipt.read_text())
        for name, digest in saved["files"].items():
            if file_hash(receipt.parent / name) != digest:
                raise ValueError("Collected graph receipt failed validation")
        complete.append(dict(city_id=saved["provenance"]["city_id"], traffic_index=saved["provenance"]["target_value"],
            collection_tier="full_drive_GHSL_proxy", graph_path=(receipt.parent / "cleaned/directed.graphml").relative_to(build).as_posix(),
            boundary_path=saved["provenance"]["boundary_path"], snapshot_utc=snapshot,
            nodes=saved["audit"]["nodes"], directed_edges=saved["audit"]["directed_edges"]))
    pd.DataFrame(complete, columns=["city_id", "traffic_index", "collection_tier", "graph_path", "boundary_path", "snapshot_utc", "nodes", "directed_edges"]).to_csv(out / "manifest.csv", index=False)
    write_json(out / "collection_summary.json", dict(attempted=len(ready), complete_total=len(complete),
        attempt_status_counts=result.status.value_counts().to_dict(),
        note="Raw legacy dataset and labels unchanged; no fake or imputed traffic labels"))
    print(result.to_string(index=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--city-id", action="append", dest="city_ids")
    parser.add_argument("--all-ready", action="store_true")
    parser.add_argument("--endpoint", default="https://overpass-api.de/api")
    args = parser.parse_args()
    collect(args.build_dir, args.limit, args.city_ids, args.all_ready, args.endpoint)


if __name__ == "__main__":
    main()
