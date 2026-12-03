"""Conservative GHSL matching and unit validation; metadata never becomes X."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import Point, box
from shapely.ops import transform

from .data import file_hash, normalize_name, write_json

NUMERIC_FEATURES = ["population", "population_density_people_per_km2", "road_density_km_per_km2"]
ID = "Urban centre ID"
NAME = "Urban centre main name - 2025"
NAMES = "Urban centre list of city names - 2025"
COUNTRY = "Country name (GADM) - 2025"
UN_COUNTRY = "Country name (UN World Population Prospects) - 2025"
AREA = "Urban centre area (km2) - 2025"
POP = "Urban centre population (people) - 2025"
LENGTH = "Total road length (m) - 2024"
DENSITY = "Road network density (m/m2) - 2024"
INDICATORS = {AREA: "GC_UCA_KM2_2025", POP: "GC_POP_TOT_2025",
              LENGTH: "IN_ROA_LEN_2024", DENSITY: "IN_ROA_DEN_2024"}
COUNTRY_ALIASES = {
    "united_states_of_america": "united_states", "czech_republic": "czechia",
    "russian_federation": "russia", "republic_of_korea": "south_korea",
    "korea_republic_of": "south_korea", "viet_nam": "vietnam",
    "iran_islamic_republic_of": "iran", "turkiye": "turkey",
    "hong_kong_china": "china", "hong_kong": "china",
    "china_taiwan_province_of_china": "taiwan", "venezuela_bolivarian_republic_of": "venezuela",
}
BOUNDARY_NOTE = (
    "GHSL urban-centre context, not population inside this road map. Traffic city, "
    "administrative city, map footprint and GHSL built-up urban centre can differ. "
    "Map bounding boxes are only a location check, not an exact boundary match."
)


def country_key(value):
    key = normalize_name(str(value))
    return COUNTRY_ALIASES.get(key, key)


def numeric_inputs(population, urban_area_km2, road_density_km_per_km2):
    """Strict raw-unit validation shared by matching and inference (no imputation)."""
    try:
        values = np.array([population, urban_area_km2, road_density_km_per_km2], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Supply numeric population (people), area (km2), and road density (km/km2)") from exc
    if not np.isfinite(values).all() or values[0] <= 0 or values[1] <= 0 or values[2] < 0:
        raise ValueError("Population and area must be finite and positive; road density finite and nonnegative")
    result = np.array([values[0], values[0] / values[1], values[2]], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Derived population density is not finite")
    return result


def plausibility_flags(values, area):
    """Conservative review thresholds, not claims about physical limits."""
    flags = []
    if values[0] < 1000 or values[0] > 100_000_000:
        flags.append("population outside 1,000..100,000,000 people")
    if area < 1 or area > 100_000:
        flags.append("area outside 1..100,000 km2")
    if values[1] < 10 or values[1] > 100_000:
        flags.append("population density outside 10..100,000 people/km2")
    if values[2] > 100:
        flags.append("road density above 100 km/km2")
    return flags


def context_paths(root):
    base = Path(root) / "city_ghs_urban"
    def theme(name, suffix):
        stem = f"GHS_UCDB_THEME_{name}_GLOBE_R2024A"
        return base / (stem + "_V1_2") / (stem + suffix)
    return {"general": theme("GENERAL_CHARACTERISTICS", ".csv"),
            "infrastructure": theme("INFRASTRUCTURES", ".csv"),
            "geometry": theme("GENERAL_CHARACTERISTICS", ".gpkg"),
            "dictionary": base / "column_dictionary.csv",
            "worldcities": Path(root) / "city_master/worldcities.csv"}


def checked_join(general, infrastructure, out):
    """Duplicate keys are fatal even when their values happen to agree."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    duplicates = []
    for name, frame in [("general", general), ("infrastructure", infrastructure)]:
        bad = frame[frame[ID].isna() | frame[ID].duplicated(False)].copy()
        bad["table"] = name
        duplicates.append(bad)
    duplicate = pd.concat(duplicates, ignore_index=True)
    duplicate.to_csv(out / "duplicate_ghsl_ids.csv", index=False)
    if len(duplicate):
        raise ValueError("Duplicate/missing GHSL IDs; inspect duplicate_ghsl_ids.csv")
    joined = general.merge(infrastructure[[ID, LENGTH, DENSITY]], on=ID,
                           how="outer", validate="one_to_one", indicator=True)
    write_json(out / "join_audit.json", {"general_rows": len(general),
               "infrastructure_rows": len(infrastructure), "joined_rows": len(joined),
               "cardinality": "one_to_one", "join_status": joined._merge.value_counts().to_dict()})
    joined.loc[joined._merge != "both"].to_csv(out / "unpaired_theme_ids.csv", index=False)
    return joined


def load_context_tables(root, out):
    paths = context_paths(root)
    # Explicit readable-header contract. Original GPKG codes are mapped separately.
    general = pd.read_csv(paths["general"], usecols=[ID, NAME, NAMES, COUNTRY, UN_COUNTRY, AREA, POP], dtype=str)
    infra = pd.read_csv(paths["infrastructure"], usecols=[ID, LENGTH, DENSITY], dtype=str)
    for frame in (general, infra):
        ids = pd.to_numeric(frame[ID], errors="raise")
        if ids.isna().any() or (ids % 1 != 0).any():
            raise ValueError("GHSL IDs must be nonmissing integers")
        frame[ID] = ids.astype(int).astype(str)
    dictionary = pd.read_csv(paths["dictionary"]).fillna("")
    definitions = []
    for name, code in INDICATORS.items():
        theme = "Infrastructures" if name in [LENGTH, DENSITY] else "General Characteristics"
        rows = dictionary[(dictionary["Dataset theme"] == theme) & (dictionary["Readable name"] == name)]
        if len(rows) != 1 or rows.iloc[0]["Original code"] != code:
            raise ValueError(f"Unexpected indicator dictionary for {name}; review headers/units")
        definitions.extend(rows.to_dict("records"))
    write_json(Path(out) / "indicator_definitions.json", definitions)
    table = checked_join(general, infra, out)
    # Preserve exact textual values as well as parsed source-unit values.
    for field, column in [("population", POP), ("urban_area_km2", AREA),
                          ("road_length_m", LENGTH), ("road_density_m_per_m2", DENSITY)]:
        table[field + "_raw"] = table[column]
        table[field] = pd.to_numeric(table[column], errors="coerce")
    table["population_density_people_per_km2"] = table.population / table.urban_area_km2
    table["road_density_km_per_km2"] = table.road_density_m_per_m2 * 1000
    table["road_density_from_length_km_per_km2"] = table.road_length_m / 1000 / table.urban_area_km2
    reasons = []
    for row in table.to_dict("records"):
        flags = []
        try:
            values = numeric_inputs(row["population"], row["urban_area_km2"], row["road_density_km_per_km2"])
            flags.extend(plausibility_flags(values, row["urban_area_km2"]))
            length = row["road_length_m"]
            if np.isfinite(length):
                if length < 0 or not np.isclose(values[2], row["road_density_from_length_km_per_km2"], rtol=.02, atol=.02):
                    flags.append("road density disagrees with length/area (2% relative + 0.02 km/km2 tolerance)")
        except ValueError as exc:
            flags.append(str(exc))
        if row["_merge"] != "both":
            flags.append("missing thematic counterpart")
        reasons.append("; ".join(flags))
    table["numeric_issue"] = reasons
    table.loc[table.numeric_issue != ""].to_csv(Path(out) / "invalid_numeric_values.csv", index=False)
    write_json(Path(out) / "context_sources.json", {key: {"path": p.relative_to(root).as_posix(), "sha256": file_hash(p)} for key, p in paths.items()})
    return table, paths


def load_geometries(path):
    """Read the inspected GPKG layer in its declared CRS, without GDAL."""
    layer = "GHSL_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        meta = db.execute("SELECT column_name,srs_id FROM gpkg_geometry_columns WHERE table_name=?", (layer,)).fetchone()
        if meta != ("geom", 54009):
            raise ValueError(f"Unexpected GHSL geometry metadata: {meta}")
        wkt = db.execute("SELECT definition FROM gpkg_spatial_ref_sys WHERE srs_id=?", (meta[1],)).fetchone()[0]
        rows = db.execute(f'SELECT ID_UC_G0, geom FROM "{layer}"').fetchall()
    geometries, invalid = {}, []
    for identifier, blob in rows:
        if str(identifier) in geometries:
            raise ValueError("Duplicate geometry GHSL ID")
        if blob[:2] != b"GP":
            raise ValueError("Invalid GeoPackage geometry header")
        envelope = (blob[3] >> 1) & 7
        offset = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[envelope]
        geometry = from_wkb(blob[offset:])
        if geometry.is_empty or not geometry.is_valid:
            invalid.append(str(identifier))
            continue
        geometries[str(identifier)] = geometry
    return geometries, Transformer.from_crs("EPSG:4326", wkt, always_xy=True).transform, invalid


def choose_context_candidate(candidates, override=None):
    """No fuzzy matches, nearest-only matches, or first-of-many selection."""
    if override is not None:
        if not str(override.get("evidence", "")).strip():
            raise ValueError("Override needs reviewed evidence")
        selected = [c for c in candidates if c["ghsl_urban_centre_id"] == str(override["ghsl_urban_centre_id"])]
    else:
        selected = [c for c in candidates if c["name_match"] and c["location_match"]]
    if len(selected) != 1:
        raise ValueError("ambiguous" if len(selected) > 1 else "unmatched")
    if not selected[0]["location_match"]:
        raise ValueError("Override failed geographic check")
    return selected[0]


def match_context(manifest, audit, table, paths, override_path, out):
    out = Path(out)
    geometries, project, invalid = load_geometries(paths["geometry"])
    write_json(out / "geometry_audit.json", dict(crs="ESRI:54009", invalid_ids=invalid,
               policy="Invalid/empty polygons excluded from geographic matching; no silent repair"))
    overrides = pd.read_csv(override_path, dtype=str).fillna("")
    if overrides.city_id.duplicated().any():
        raise ValueError("Duplicate city context overrides")
    unknown = set(overrides.city_id) - set(manifest.city_id)
    if unknown:
        raise ValueError(f"Overrides reference missing manifest cities: {sorted(unknown)}")
    override_map = overrides.set_index("city_id").to_dict("index")
    # Population is deliberately NOT read from worldcities.
    world = pd.read_csv(paths["worldcities"], usecols=["city", "city_ascii", "lat", "lng", "country", "admin_name", "id"])
    world["country_key"] = world.country.map(country_key)
    world["name_key"] = world.city.fillna("").map(normalize_name)
    world["ascii_key"] = world.city_ascii.fillna("").map(normalize_name)
    bounds = {entry["item"]: entry["graph_bounds"] for entry in audit["matching"]
              if entry["kind"] == "folder" and entry["status"] == "included"}
    all_candidates, records, exclusions = [], [], []
    source_records = table.to_dict("records")
    for city in manifest.to_dict("records"):
        bbox = bounds[Path(city["image_path"]).parent.name]
        extent = box(*bbox)
        name_key, nation = normalize_name(city["city"]), country_key(city["country"])
        places = world[(world.country_key == nation) & ((world.name_key == name_key) | (world.ascii_key == name_key))]
        places = places[places.apply(lambda p: extent.buffer(.05).covers(Point(p.lng, p.lat)), axis=1)]
        # The administrative region is retained as evidence; the map footprint
        # disambiguates geographically instead of guessing region abbreviations.
        if len(places) == 1:
            place = places.iloc[0]
            point = Point(place.lng, place.lat)
            location_evidence = f"worldcities id={place.id}; admin={place.admin_name}; point inside map bounds +0.05 degrees"
        else:
            point = extent.centroid
            location_evidence = f"graph bounding-box centre; {len(places)} qualified worldcities points; no first candidate selected"
        projected_point, projected_extent = transform(project, point), transform(project, extent)
        override = override_map.get(city["city_id"])
        candidates = []
        for row in source_records:
            if nation not in {country_key(row[COUNTRY]), country_key(row[UN_COUNTRY])}:
                continue
            identifier = row[ID]
            geometry = geometries.get(identifier)
            names = {normalize_name(n.strip()) for n in (str(row[NAME]) + ";" + str(row[NAMES])).split(";")}
            name_match = name_key in names
            distance = geometry.distance(projected_point) if geometry is not None else float("inf")
            intersects = geometry is not None and geometry.intersects(projected_extent)
            # 2 km tolerance accommodates the GHSL 1 km raster boundary.
            location_match = bool(intersects and distance <= 2000)
            if not (name_match or location_match or (override and identifier == override["ghsl_urban_centre_id"])):
                continue
            candidates.append(dict(city_id=city["city_id"], ghsl_urban_centre_id=identifier,
                ghsl_name=row[NAME], name_match=name_match, location_match=location_match,
                geometry_available=geometry is not None,
                distance_to_urban_centre_m=distance if np.isfinite(distance) else None,
                ghsl_country=row[COUNTRY], location_evidence=location_evidence,
                verification_lon=point.x, verification_lat=point.y))
        all_candidates.extend(candidates)
        try:
            match = choose_context_candidate(candidates, override)
        except ValueError as exc:
            reason = str(exc)
            relevant = [c for c in candidates if c["name_match"] or (override and c["ghsl_urban_centre_id"] == override["ghsl_urban_centre_id"])]
            if relevant and not any(c["geometry_available"] for c in relevant):
                reason += ": corresponding GHSL polygon is invalid or unavailable"
            elif relevant and not any(c["location_match"] for c in relevant):
                reason += ": verification point exceeds 2 km polygon tolerance or map does not intersect"
            elif not candidates:
                reason += ": no name/country or geographic candidate"
            else:
                reason += ": candidate names require explicit reviewed override"
            exclusions.append(dict(city_id=city["city_id"], city=city["city"], reason=reason))
            continue
        source = table.loc[table[ID] == match["ghsl_urban_centre_id"]].iloc[0].to_dict()
        record = dict(city, **{k: v for k, v in match.items() if k != "city_id"})
        record.update({k: v for k, v in source.items() if k != "_merge"})
        record.update(match_method="reviewed override" if override else "exact name + country + geographic check",
                      match_evidence=override["evidence"] if override else location_evidence,
                      boundary_note=BOUNDARY_NOTE, population_year=2025, area_year=2025, road_year=2024,
                      population_indicator=INDICATORS[POP], area_indicator=INDICATORS[AREA],
                      road_density_indicator=INDICATORS[DENSITY], road_length_indicator=INDICATORS[LENGTH],
                      general_source=paths["general"].name, infrastructure_source=paths["infrastructure"].name)
        records.append(record)
        if source["numeric_issue"]:
            exclusions.append(dict(city_id=city["city_id"], city=city["city"], reason="numeric review required: " + source["numeric_issue"]))
    matched = pd.DataFrame(records)
    candidate_frame = pd.DataFrame(all_candidates)
    excluded = pd.DataFrame(exclusions, columns=["city_id", "city", "reason"])
    candidate_frame.to_csv(out / "ghsl_candidates.csv", index=False)
    candidate_frame[candidate_frame.city_id.isin(excluded.loc[excluded.reason.str.startswith("ambiguous"), "city_id"])].to_csv(out / "ambiguous_candidates.csv", index=False)
    excluded.to_csv(out / "context_exclusions.csv", index=False)
    excluded[~excluded.reason.str.startswith("numeric review")].to_csv(out / "unmatched_context.csv", index=False)
    matched.to_csv(out / "matched_context.csv", index=False)
    if matched.empty:
        raise ValueError("No geographic GHSL matches; inspect ghsl_candidates.csv")
    matched[matched.ghsl_urban_centre_id.duplicated(False)].to_csv(out / "shared_urban_centres.csv", index=False)
    cohort = matched[matched.numeric_issue == ""].sort_values("city_id").reset_index(drop=True)
    cohort.to_csv(out / "comparison_manifest.csv", index=False)
    overrides.to_csv(out / "ghsl_overrides_snapshot.csv", index=False)
    write_json(out / "context_coverage.json", dict(valid_images=len(manifest), matched=len(matched),
        retained=len(cohort), excluded=len(excluded), exclusion_reasons=excluded.reason.value_counts().to_dict(),
        boundary_limitation=BOUNDARY_NOTE))
    return cohort, matched
