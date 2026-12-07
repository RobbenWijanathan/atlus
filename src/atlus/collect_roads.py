"""Resumable collection of country/state-qualified Numbeo urban main-road crops.

Run from the repository root with PYTHONPATH=src. See dataset/README.md.
No traffic values are inferred. Existing valid graphs are never rewritten.
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from pyproj import CRS, Geod
from pyproj.exceptions import CRSError
from shapely import from_wkt
from shapely.errors import GEOSException

from .data import city_identity, file_hash, fingerprint, normalize_name
from .graph_cleaning import MAJOR_ROADS, crop_main_roads, tag_values

VERSION = "urban_major_roads_v1"
VALIDATION_VERSION = "urban_major_validation_v1"
VALIDATOR_CODE_SHA256 = file_hash(Path(__file__))
NS = "{http://graphml.graphdrawing.org/xmlns}"
GEOD = Geod(ellps="WGS84")
PROJECT = Path(__file__).resolve().parents[2]
FILTER = '["highway"~"^(motorway|trunk|primary|secondary)(_link)?$"]'
DEFAULT_ENDPOINTS = ["https://ovp.dresel.systems/{region}/interpreter",
                     "https://overpass.private.coffee/api/interpreter"]
USER_AGENT = "AtlusAcademicDataset/3 (+https://github.com/RobbenWijanathan/atlus)"
LOG = logging.getLogger("atlus.collect_roads")
COUNTRIES = {"united_states_of_america": "united_states", "czechia": "czech_republic",
             "turkiye": "turkey", "hong_kong_china": "china", "hong_kong": "china", "korea_south": "south_korea"}
HASH_MEMO = {}
US_STATES = dict(zip(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split(),
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|District of Columbia|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming".split("|")))
CA_STATES = dict(zip("AB BC MB NB NL NS NT NU ON PE QC SK YT".split(),
    "Alberta|British Columbia|Manitoba|New Brunswick|Newfoundland and Labrador|Nova Scotia|Northwest Territories|Nunavut|Ontario|Prince Edward Island|Quebec|Saskatchewan|Yukon".split("|")))


def now():
    return datetime.now(timezone.utc).isoformat()


def verified_hash(path):
    """Hash once per process; a later invocation always rehashes saved files."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in HASH_MEMO:
        HASH_MEMO[key] = file_hash(path)
    return HASH_MEMO[key]


def endpoint_region(country, longitude=None):
    key = country_key(country)
    # The service's Asian extract also contains Volga cities such as Kazan;
    # its European extract returned empty there. This is provider routing,
    # not a classification of the city's continent or a crop boundary.
    if key == "russia" and longitude is not None and float(longitude) >= 45:
        return "api-as"
    regions = {
        "api-na": "Canada|United States|Mexico",
        "api-ca": "Costa Rica|Guatemala|El Salvador|Panama|Dominican Republic|Puerto Rico",
        "api-sa": "Argentina|Brazil|Chile|Colombia|Ecuador|Peru|Uruguay|Venezuela",
        "api-af": "Egypt|Kenya|Morocco|Namibia|Nigeria|South Africa|Tunisia",
        "api-oc": "Australia|New Zealand",
        "api-as": "Bahrain|Bangladesh|China|Hong Kong (China)|India|Indonesia|Iran|Israel|Japan|Jordan|Kazakhstan|Kuwait|Lebanon|Malaysia|Nepal|Oman|Pakistan|Philippines|Qatar|Saudi Arabia|Singapore|South Korea|Sri Lanka|Taiwan|Thailand|United Arab Emirates|Uzbekistan|Vietnam",
    }
    for region, countries in regions.items():
        if key in {country_key(c) for c in countries.split("|")}:
            return region
    return "api"  # Europe, including the supplied Russian and Turkish cities.


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def atomic_replace(temporary, path):
    """OneDrive/antivirus may briefly hold the old file open on Windows."""
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(.1 * 2**attempt, 2))


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Traffic labels do not change as roads download; avoid rewriting that file
    # (and fighting sync clients) after every successful city.
    if path.exists() and path.read_bytes() == content:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    atomic_replace(temporary, path)


def write_json(path, value):
    atomic_bytes(path, json.dumps(value, indent=2, allow_nan=False).encode("utf-8"))


def write_csv(path, rows, fields):
    """Atomic replacement: a stopped writer never publishes a partial table."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode("utf-8"))


def match_name(value):
    # Match accented names without changing the established file/ID convention.
    return normalize_name(value.translate(str.maketrans({"Ł": "L", "ł": "l", "ø": "o", "Ø": "O"})))


def country_key(value):
    key = match_name(value)
    return COUNTRIES.get(key, key)


def region_key(value, country):
    mapping = US_STATES if country_key(country) == "united_states" else CA_STATES if country_key(country) == "canada" else {}
    return match_name(mapping.get(value, value))


def source_path(root):
    # Also accept the directory form mentioned in the request, if supplied later.
    candidates = [root / "numbeo_traffic_index.csv", root / "raw/numbeo_traffic_index.csv"]
    directory = root / "numbeo_traffic_index"
    if directory.is_dir():
        candidates.extend(sorted(directory.glob("*.csv")))
    found = [p for p in candidates if p.is_file()]
    if not found:
        raise ValueError("No authoritative Numbeo CSV found")
    if len({file_hash(p) for p in found}) != 1:
        raise ValueError("Conflicting authoritative Numbeo sources")
    return found[0]


def load_source(root, expected=342):
    path = source_path(root)
    rows = read_csv(path)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} supplied records, found {len(rows)}")
    seen = set()
    for number, row in enumerate(rows, 2):
        ident = city_identity(row["City"])
        if not ident or ident in seen:
            raise ValueError(f"Duplicate/invalid city at source line {number}")
        seen.add(ident)
        # Invalid/missing labels remain visible, never substituted or dropped.
        row["city_id"] = ident
        row["graph_file"] = f"roads/{ident}.graphml"
        row["label_valid"] = finite(row.get("Traffic Index"), minimum=0)
    return rows


def finite(value, minimum=None):
    try:
        result = float(value)
        return math.isfinite(result) and (minimum is None or result >= minimum)
    except (ValueError, TypeError):
        return False


def inspect_graph(path):
    """Stream GraphML to validate every node/edge, including truncated XML."""
    keys, meta, nodes, refs, types = {}, {}, {}, [], set()
    edge_count = graph_count = 0
    directed = False
    for event, element in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            if element.tag == NS + "graph":
                graph_count += 1
                if graph_count != 1:
                    raise ValueError("Expected one road graph per GraphML file")
                directed = element.get("edgedefault") == "directed"
            continue
        if element.tag == NS + "key":
            keys[element.get("id")] = (element.get("for"), element.get("attr.name"))
        elif element.tag == NS + "data":
            scope, name = keys.get(element.get("key"), (None, None))
            if scope == "graph":
                meta[name] = element.text or ""
        elif element.tag == NS + "node":
            attrs = {keys[d.get("key")][1]: d.text for d in element.findall(NS + "data")}
            lon, lat = float(attrs["x"]), float(attrs["y"])
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("Invalid or nonfinite node coordinates")
            if element.get("id") in nodes:
                raise ValueError("Duplicate node ID")
            nodes[element.get("id")] = (lon, lat)
            element.clear()
        elif element.tag == NS + "edge":
            attrs = {keys[d.get("key")][1]: d.text for d in element.findall(NS + "data")}
            highway = set(tag_values(attrs.get("highway")))
            if not highway or not highway <= MAJOR_ROADS:
                raise ValueError(f"Missing/excluded road classes: {sorted(highway)}")
            if not finite(attrs.get("length")) or float(attrs["length"]) <= 0:
                raise ValueError("Missing/nonpositive/nonfinite road length")
            if attrs.get("geometry"):
                geometry = from_wkt(attrs["geometry"])
                if geometry.is_empty or geometry.geom_type != "LineString" or not all(math.isfinite(v) for xy in geometry.coords for v in xy):
                    raise ValueError("Invalid/nonfinite road geometry")
                if any(not (-180 <= xy[0] <= 180 and -90 <= xy[1] <= 90) for xy in geometry.coords):
                    raise ValueError("Road geometry outside EPSG:4326")
            if element.get("directed", "true") == "false":
                raise ValueError("Undirected edge in directed road graph")
            types.update(highway)
            refs.append((element.get("source"), element.get("target")))
            edge_count += 1
            element.clear()
    if not directed or not nodes or not edge_count:
        raise ValueError("Empty or undirected graph")
    if any(u not in nodes or v not in nodes for u, v in refs):
        raise ValueError("Edge references an absent node")
    if CRS.from_user_input(meta.get("crs", "")) != CRS.from_epsg(4326):
        raise ValueError("Graph must use EPSG:4326")
    lon, lat = float(meta["crop_centre_lon"]), float(meta["crop_centre_lat"])
    width = float(meta["crop_half_width_km"])
    if not finite(lon) or not finite(lat) or abs(lon) > 180 or abs(lat) > 90 or width != 10:
        raise ValueError("Missing/invalid established 10 km urban centre crop")
    bounds = crop_bounds(lon, lat)
    if any(not (bounds[0]-1e-6 <= x <= bounds[2]+1e-6 and bounds[1]-1e-6 <= y <= bounds[3]+1e-6) for x, y in nodes.values()):
        raise ValueError("Graph extends beyond the urban centre crop")
    return dict(metadata=meta, nodes=len(nodes), edges=edge_count, highway_classes=sorted(types),
                bounds=[min(x for x, y in nodes.values()), min(y for x, y in nodes.values()),
                        max(x for x, y in nodes.values()), max(y for x, y in nodes.values())])


def crop_bounds(lon, lat, half_width_km=10):
    distance = half_width_km * 1000
    west = GEOD.fwd(lon, lat, 270, distance)[0]
    east = GEOD.fwd(lon, lat, 90, distance)[0]
    south = GEOD.fwd(lon, lat, 180, distance)[1]
    north = GEOD.fwd(lon, lat, 0, distance)[1]
    if not west < east or not south < north:
        raise ValueError("Date-line/polar crop requires explicit review")
    return west, south, east, north


def build_catalog(root, rows, matches_path):
    world = read_csv(root / "raw/worldcities.csv")
    world_by_id = {w["id"]: w for w in world}
    world_by_name = {}
    for w in world:
        for name in {match_name(w["city"]), match_name(w["city_ascii"])}:
            world_by_name.setdefault((country_key(w["country"]), name), []).append(w)
    overrides = read_csv(matches_path) if matches_path.exists() else []
    if len({r["city_id"] for r in overrides}) != len(overrides):
        raise ValueError("Duplicate reviewed city matches")
    reviewed = {r["city_id"]: r for r in overrides}
    catalog = []
    for row in rows:
        parts = [s.strip() for s in row["City"].split(",")]
        city, region, country = parts[0], ", ".join(parts[1:-1]), parts[-1]
        entry = dict(row, city=city, region=region, country=country, longitude="", latitude="",
                     worldcity_id="", match_status="unresolved", centre_source="")
        override = reviewed.get(row["city_id"])
        if override:
            if not override.get("evidence"):
                raise ValueError(f"Reviewed match lacks evidence: {row['city_id']}")
            candidates = [world_by_id[override["worldcity_id"]]] if override.get("worldcity_id") in world_by_id else []
        else:
            candidates = [w for w in world_by_name.get((country_key(country), match_name(city)), [])
                          if not region or region_key(region, country) == match_name(w["admin_name"])]
        if len(candidates) == 1:
            w = candidates[0]
            if country_key(w["country"]) != country_key(country) or (region and region_key(region, country) != match_name(w["admin_name"])):
                raise ValueError(f"Reviewed country/state mismatch: {row['City']}")
            entry.update(longitude=w["lng"], latitude=w["lat"], worldcity_id=w["id"],
                         match_status="qualified_worldcities", centre_source=f"worldcities:{w['id']}")
        elif override and not override.get("worldcity_id"):
            # Manual points are qualified explicitly and always retain evidence.
            if country_key(override["country"]) != country_key(country) or region_key(override.get("region", ""), country) != region_key(region, country):
                raise ValueError(f"Reviewed coordinate country/state mismatch: {row['City']}")
            entry.update(longitude=override["longitude"], latitude=override["latitude"],
                         match_status="reviewed_point", centre_source=override["evidence"])
        # Legacy graphs can contain an urban point instead of a sprawling municipality point.
        if entry["match_status"] == "unresolved" and (root / row["graph_file"]).exists():
            # Use the previously reviewed exact-ID world record, never row order/fuzzy matches.
            manifest_path = root / "processed/city_manifest.csv"
            legacy = [r for r in read_csv(manifest_path) if r["city_id"] == row["city_id"]] if manifest_path.exists() else []
            if len(legacy) == 1 and legacy[0].get("worldcity_id"):
                w = [w for w in world if w["id"] == legacy[0]["worldcity_id"]]
                if len(w) == 1 and country_key(w[0]["country"]) == country_key(country) and (not region or region_key(region, country) == match_name(w[0]["admin_name"])):
                    entry.update(longitude=w[0]["lng"], latitude=w[0]["lat"], worldcity_id=w[0]["id"],
                                 match_status="legacy_qualified_worldcities", centre_source=f"worldcities:{w[0]['id']}; previous reviewed manifest")
        if override:
            entry["match_evidence"] = override["evidence"]
        catalog.append(entry)
    return catalog


def validate_city(path, city, cache):
    if not path.is_file():
        return dict(status="missing", reason="Road GraphML does not exist", nodes=0, edges=0, graph_sha256="")
    digest = verified_hash(path)
    key = fingerprint(dict(version=VALIDATION_VERSION, code_sha256=VALIDATOR_CODE_SHA256, sha256=digest, city_id=city["city_id"],
                           longitude=city["longitude"], latitude=city["latitude"], match_status=city["match_status"]))
    if key in cache:
        return cache[key]
    try:
        audit = inspect_graph(path)
        meta = audit["metadata"]
        if city_identity(meta.get("city", "")) != city["city_id"] or path.stem != city["city_id"]:
            raise ValueError("Graph metadata/filename city, country or state mismatch")
        if "country" in meta and country_key(meta["country"]) != country_key(city["country"]):
            raise ValueError("Graph country metadata mismatch")
        if "region" in meta and region_key(meta["region"], city["country"]) != region_key(city["region"], city["country"]):
            raise ValueError("Graph state/province metadata mismatch")
        if city["match_status"] == "unresolved":
            raise ValueError("City location requires a country/state-qualified review")
        if not finite(city["longitude"]) or not finite(city["latitude"]) or abs(float(city["longitude"])) > 180 or abs(float(city["latitude"])) > 90:
            raise ValueError("Qualified city point has invalid coordinates")
        distance = abs(GEOD.inv(float(city["longitude"]), float(city["latitude"]),
                                float(meta["crop_centre_lon"]), float(meta["crop_centre_lat"]))[2])
        # Administrative centroids may lie outside the sampled urban core (Anchorage).
        if distance > 30_000:
            raise ValueError(f"Urban crop is {distance/1000:.1f} km from qualified city point; review required")
        result = dict(status="valid", reason="Validated identity, qualified location, crop, nodes, edges, road classes and lengths",
                      nodes=audit["nodes"], edges=audit["edges"], graph_sha256=digest,
                      crop_centre_lon=meta["crop_centre_lon"], crop_centre_lat=meta["crop_centre_lat"],
                      bounds=audit["bounds"], highway_classes=audit["highway_classes"])
    except (ValueError, KeyError, TypeError, ET.ParseError, CRSError, GEOSException) as exc:
        result = dict(status="invalid", reason=f"{type(exc).__name__}: {exc}", nodes=0, edges=0, graph_sha256=digest)
    cache[key] = result
    return result


def preserve_originals(root):
    old = root / "traffic_index.csv"
    backup = root / "raw/legacy_traffic_index.csv"
    if old.exists() and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old, backup)
    inventory = root / "raw/legacy_road_inventory.json"
    if not inventory.exists():
        write_json(inventory, dict(created_utc=now(), files={p.name: file_hash(p) for p in sorted((root / "roads").glob("*.graphml"))}))


def publish(root, catalog, cache, state, progress=False):
    """Always include every supplied city, including missing graphs and labels."""
    records = []
    for i, city in enumerate(catalog, 1):
        audit = validate_city(root / city["graph_file"], city, cache)
        error = state.get(city["city_id"], {})
        records.append(dict(city, **audit, last_attempt_status=error.get("status", ""),
                            last_error=error.get("error", "")))
        if progress and i % 50 == 0:
            LOG.info("Coverage validated: %s/%s", i, len(catalog))
    fields = ["City", "Traffic Index", "graph_file", "city_id", "country", "region", "Rank",
              "label_valid", "status", "reason", "nodes", "edges", "graph_sha256", "longitude", "latitude",
              "worldcity_id", "match_status", "centre_source", "match_evidence", "last_attempt_status", "last_error"]
    write_csv(root / "city_catalog.csv", records, fields)
    write_csv(root / "traffic_index.csv", records, ["City", "Traffic Index", "graph_file", "city_id"])
    report = root / "reports/road_collection"
    write_csv(report / "coverage.csv", records, fields)
    write_csv(report / "missing_cities.csv", [r for r in records if r["status"] != "valid" or not r["label_valid"]], fields)
    write_csv(report / "completed_cities.csv", [r for r in records if r["status"] == "valid" and r["label_valid"]], fields)
    supplied = {r["city_id"] for r in records}
    extras = [p.name for p in sorted((root / "roads").glob("*.graphml")) if p.stem not in supplied]
    complete = [r for r in records if r["status"] == "valid" and r["label_valid"]]
    summary = dict(updated_utc=now(), source=source_path(root).relative_to(root).as_posix(),
                   source_sha256=file_hash(source_path(root)), supplied_records=len(records),
                   valid_road_and_label_records=len(complete), valid_road_records=sum(r["status"] == "valid" for r in records),
                   valid_label_records=sum(r["label_valid"] for r in records),
                   missing_road_records=sum(r["status"] == "missing" for r in records),
                   invalid_road_records=sum(r["status"] == "invalid" for r in records),
                   unresolved_location_records=sum(r["match_status"] == "unresolved" for r in records),
                   complete=len(complete) == len(records) == 342,
                   preserved_extra_graphs=extras,
                   failures={r["city_id"]: r["last_error"] for r in records if r["status"] != "valid" and r["last_error"]},
                   boundary_note="Established 20 km by 20 km city-centre sample, not a full urban extent or administrative polygon. Existing smaller coverage is preserved.",
                   validation_version=VALIDATION_VERSION)
    write_json(report / "summary.json", summary)
    write_json(root / "outputs/road_collection/validation_cache.json", cache)
    LOG.info("Coverage: %s/%s valid matching road/label pairs; %s missing, %s invalid; complete=%s",
             len(complete), len(records), summary["missing_road_records"], summary["invalid_road_records"], summary["complete"])
    return records, summary


def load_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def validate_osm(content):
    doc = ET.fromstring(content)
    if doc.tag != "osm" or doc.find("remark") is not None:
        raise ValueError("Overpass returned an error/remark or a non-OSM response: " + content.decode("utf-8", errors="replace")[:600])
    nodes = {n.get("id") for n in doc.findall("node")}
    ways = doc.findall("way")
    if not nodes or not ways:
        raise ValueError("Overpass returned no major-road network")
    for way in ways:
        tags = {t.get("k"): t.get("v") for t in way.findall("tag")}
        if tags.get("highway") not in MAJOR_ROADS:
            raise ValueError("Overpass included excluded highway class")
        if any(n.get("ref") not in nodes for n in way.findall("nd")):
            raise ValueError("Overpass returned an incomplete way")
    return doc.find("meta").get("osm_base", "") if doc.find("meta") is not None else ""


def fetch_osm(city, work, endpoints, attempts=4, timeout=180, pause=5, backoff=10):
    """Bounded retries; only complete XML is cached. One request at a time."""
    import requests
    west, south, east, north = crop_bounds(float(city["longitude"]), float(city["latitude"]), 10.5)
    query = f'[out:xml][timeout:{timeout}];way{FILTER}({south:.7f},{west:.7f},{north:.7f},{east:.7f});(._;>;);out body;'
    digest = hashlib.sha256(query.encode()).hexdigest()
    cached = work / "overpass_cache" / f"{digest}.osm"
    receipt = cached.with_suffix(".json")
    if cached.exists():
        try:
            stamp = validate_osm(cached.read_bytes())
            meta = load_json(receipt, {})
            if meta.get("sha256") == file_hash(cached) and meta.get("query") == query:
                LOG.info("%s: reused verified raw OSM cache", city["city_id"])
                return cached, meta
        except (ValueError, ET.ParseError):
            LOG.warning("Rejecting incomplete/corrupt raw cache %s", cached.name)
    last_error = ""
    for attempt in range(attempts):
        endpoint = endpoints[attempt % len(endpoints)].replace("{region}", endpoint_region(city["country"], city["longitude"]))
        wait = pause if attempt == 0 else max(pause, min(backoff * 2**(attempt-1), 60))
        LOG.info("%s: request attempt %s/%s to %s (pause %.1fs)", city["city_id"], attempt+1, attempts, endpoint, wait)
        time.sleep(wait)
        try:
            response = requests.post(endpoint, data={"data": query}, timeout=(15, timeout+20),
                                     headers={"User-Agent": USER_AGENT})
            response.raise_for_status()
            stamp = validate_osm(response.content)
            cached.parent.mkdir(parents=True, exist_ok=True)
            temporary = cached.with_suffix(".osm.tmp")
            temporary.write_bytes(response.content)
            atomic_replace(temporary, cached)
            meta = dict(query=query, endpoint=endpoint, retrieved_utc=now(), osm_base_utc=stamp,
                        sha256=file_hash(cached), city_id=city["city_id"], version=VERSION)
            write_json(receipt, meta)
            return cached, meta
        except (requests.RequestException, ValueError, ET.ParseError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            LOG.warning("%s: %s", city["city_id"], last_error)
            if isinstance(exc, requests.HTTPError) and response.status_code in {401, 403, 406}:
                # A rejected request requires configuration changes, not repeated traffic.
                raise RuntimeError(last_error) from exc
            if isinstance(exc, requests.HTTPError) and response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "60")
                raise RuntimeError(f"Rate limited; Retry-After={retry_after}; resume later. {last_error}") from exc
    raise RuntimeError(f"All {attempts} bounded attempts failed: {last_error}")


def download_city(root, city, work, args, cache, prepared=None):
    import osmnx as ox
    target = root / city["graph_file"]
    if validate_city(target, city, cache)["status"] == "valid":
        LOG.info("SKIPPED valid existing graph: %s", city["City"])
        return
    raw, receipt = prepared if prepared is not None else fetch_osm(city, work, args.endpoint, args.attempts, args.timeout, args.pause, args.backoff)
    # graph_from_xml is offline and avoids OSMnx's unbounded HTTP retry recursion.
    graph = ox.graph_from_xml(raw, simplify=False, retain_all=True)
    graph = ox.simplification.simplify_graph(graph, remove_rings=False)
    graph = crop_main_roads(graph, float(city["longitude"]), float(city["latitude"]))
    graph.graph.update(city=city["City"], city_id=city["city_id"], country=city["country"], region=city["region"],
                       crop_centre_lon=float(city["longitude"]), crop_centre_lat=float(city["latitude"]),
                       crop_centre_source=city["centre_source"], crop_half_width_km=10,
                       crop_policy="city-centre box; retain nodes inside box; original coverage may be smaller",
                       road_scope="motorway, trunk, primary, secondary, and their link roads",
                       collection_version=VERSION, osm_base_utc=receipt["osm_base_utc"],
                       retrieved_utc=receipt["retrieved_utc"], raw_osm_sha256=receipt["sha256"],
                       query_sha256=hashlib.sha256(receipt["query"].encode()).hexdigest())
    temporary_dir = work / "staging"
    temporary_dir.mkdir(parents=True, exist_ok=True)
    temporary = temporary_dir / target.name
    ox.save_graphml(graph, temporary)
    audit = validate_city(temporary, city, cache)
    if audit["status"] != "valid":
        raise ValueError(f"Downloaded graph failed validation: {audit['reason']}")
    if target.exists():
        if validate_city(target, city, cache)["status"] == "valid":
            LOG.info("Preserving valid graph created while this city downloaded: %s", city["City"])
            return
        # Replacements become visible only after validation; keep original invalid bytes.
        backup = root / "raw/road_graph_backups" / file_hash(target) / target.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(target, backup)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(temporary, target)
    write_json(work / "receipts" / f"{city['city_id']}.json", dict(receipt, graph_sha256=file_hash(target), audit=audit))
    LOG.info("SAVED %s: %s nodes, %s edges", city["City"], audit["nodes"], audit["edges"])


def selection(path, allowed):
    selected = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ident = city_identity(line) if "," in line else line
            if ident not in allowed:
                raise ValueError(f"Unknown city in selection file: {line}")
            if ident in selected:
                raise ValueError(f"Duplicate city in selection file: {line}")
            selected.append(ident)
    return set(selected)


def run(args):
    root = args.dataset_root.resolve()
    work = root / "outputs/road_collection"
    work.mkdir(parents=True, exist_ok=True)
    # Exclusive OS lock is released even on Ctrl+C or process death. File can remain.
    lock = (work / "collector.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            lock.write(b"0")
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock.close()
        raise RuntimeError("Another collector holds this dataset lock") from exc
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(work / "progress.log", encoding="utf-8")]
    previous_level, previous_propagate = LOG.level, LOG.propagate
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        LOG.addHandler(handler)
    try:
        rows = load_source(root)
        preserve_originals(root)
        catalog = build_catalog(root, rows, args.matches)
        cache = load_json(work / "validation_cache.json", {})
        state = load_json(work / "state.json", {})
        records, summary = publish(root, catalog, cache, state, progress=True)
        report = root / "reports/road_collection"
        if not (report / "initial_coverage.csv").exists():
            shutil.copy2(report / "coverage.csv", report / "initial_coverage.csv")
            shutil.copy2(report / "summary.json", report / "initial_summary.json")
        if args.audit_only:
            return summary
        selected = selection(args.cities_file, {r["city_id"] for r in rows}) if args.cities_file else {r["city_id"] for r in rows}
        queue = [r for r in records if r["city_id"] in selected and r["status"] != "valid"]
        if args.limit:
            queue = queue[:args.limit]
        consecutive_failures = 0
        # Only HTTP/cache work may run concurrently. Graph publication, state and
        # reports remain on this one writer. Keep the prefetch window bounded.
        executor = ThreadPoolExecutor(max_workers=args.fetch_workers) if args.fetch_workers > 1 else None
        pending = {}

        def schedule(index):
            if executor and index < len(queue):
                c = queue[index]
                if c["match_status"] != "unresolved" and c["label_valid"]:
                    pending[index] = executor.submit(fetch_osm, c, work, args.endpoint,
                                                     args.attempts, args.timeout, args.pause, args.backoff)

        for ahead in range(args.fetch_workers if executor else 0):
            schedule(ahead)
        try:
            for index, city in enumerate(queue, 1):
                ident = city["city_id"]
                LOG.info("CITY %s/%s: %s", index, len(queue), city["City"])
                state[ident] = dict(status="running", started_utc=now())
                write_json(work / "state.json", state)
                try:
                    if city["match_status"] == "unresolved":
                        raise ValueError("Location unresolved; add a reviewed qualified match")
                    if not city["label_valid"]:
                        raise ValueError("Supplied Traffic Index is missing/invalid; no value invented")
                    prepared = pending.pop(index-1).result() if index-1 in pending else None
                    download_city(root, city, work, args, cache, prepared=prepared)
                    state[ident] = dict(status="complete", completed_utc=now())
                    consecutive_failures = 0
                except Exception as exc:
                    state[ident] = dict(status="failed", attempted_utc=now(), error=f"{type(exc).__name__}: {exc}")
                    LOG.error("FAILED %s: %s", city["City"], state[ident]["error"])
                    consecutive_failures += 1
                write_json(work / "state.json", state)
                records, summary = publish(root, catalog, cache, state)
                if consecutive_failures >= args.max_consecutive_failures:
                    LOG.error("Stopping after %s consecutive failures; remaining queue is preserved for resume", consecutive_failures)
                    break
                schedule(index - 1 + args.fetch_workers)
        except KeyboardInterrupt:
            LOG.warning("Interrupted safely; completed graphs and raw caches are preserved")
        finally:
            if executor:
                # At most two in-flight HTTP requests finish into their raw cache.
                # They never publish graphs after the main writer is interrupted.
                executor.shutdown(wait=True, cancel_futures=True)
            write_json(work / "state.json", state)
            records, summary = publish(root, catalog, cache, state)
        return summary
    finally:
        lock.close()
        for handler in handlers:
            LOG.removeHandler(handler)
            handler.close()
        LOG.setLevel(previous_level)
        LOG.propagate = previous_propagate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT / "dataset")
    parser.add_argument("--matches", type=Path, default=PROJECT / "configs/road_city_matches.csv")
    parser.add_argument("--cities-file", type=Path, help="One qualified label or city_id per line; # comments supported")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--endpoint", action="append", help="Full Overpass interpreter URL; repeat for fallback")
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--pause", type=float, default=5)
    parser.add_argument("--backoff", type=float, default=10)
    parser.add_argument("--max-consecutive-failures", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fetch-workers", type=int, choices=[1, 2], default=1,
                        help="Concurrent raw OSM fetches (default 1); graph writes remain sequential")
    args = parser.parse_args()
    if args.attempts < 1 or args.timeout < 1 or args.pause < 0 or args.backoff < 0 or args.max_consecutive_failures < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Retry/timeout/limit counts must be positive; delays must be nonnegative")
    args.endpoint = args.endpoint or DEFAULT_ENDPOINTS
    summary = run(args)
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
