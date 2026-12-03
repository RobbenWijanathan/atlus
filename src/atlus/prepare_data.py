"""Audit city CSVs and prepare graph-aligned tables. No training or imputation.

Run: python -m atlus.prepare_data --dataset-root dataset
The graph-only manifest keeps every validated graph/target pair. Optional GHSL
features require a recorded geographic match; name-only candidates are reports.
"""

import argparse
import csv
import hashlib
import json
import shutil
import stat
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from .data import city_identity, file_hash, fingerprint, normalize_name, write_json


VERSION = "city_metadata_v1"
PROJECT = Path(__file__).resolve().parents[2]
SOURCE_FILES = ("city_quality_of_life.csv", "ghs_urban.csv", "worldcities.csv")
CONTEXT_FEATURES = ("population", "population_density_people_per_km2")
MISSING = {"", "-", "..", "...", "n/a", "na", "nan", "none", "null", "unknown", "not available"}
GHS = {
    "Urban centre ID": "ghsl_urban_centre_id",
    "Urban centre main name - 2025": "urban_centre_name",
    "Urban centre list of city names - 2025": "city_names",
    "Country name (GADM) - 2025": "country",
    "Country name (UN World Population Prospects) - 2025": "un_country",
    "Urban centre area (km2) - 2025": "urban_area_km2",
    "Urban centre population (people) - 2025": "population",
    "Urban centre plausibility rating - 2025": "plausibility_rating",
}
ECONOMIC_RESEARCH_FIELDS = {
    "Purchasing Power Index": "purchasing_power_index",
    "Cost of Living Index": "cost_of_living_index",
    "Property Price to Income Ratio": "property_price_to_income_ratio",
}
COUNTRY_ALIASES = {
    "united_states_of_america": "united_states", "usa": "united_states",
    "czech_republic": "czechia", "russian_federation": "russia",
    "korea_south": "south_korea", "republic_of_korea": "south_korea",
    "korea_republic_of": "south_korea", "viet_nam": "vietnam",
    "turkiye": "turkey", "iran_islamic_republic_of": "iran",
    "hong_kong_china": "china", "hong_kong": "china",
    "china_taiwan_province_of_china": "taiwan",
    "venezuela_bolivarian_republic_of": "venezuela",
}
REGION_ALIASES = dict(zip(
    "AK AZ CA CO FL GA HI IL IN LA MA MD MI MN MO NC NM NV NY OH OK OR PA TN TX WA".split(),
    ["Alaska", "Arizona", "California", "Colorado", "Florida", "Georgia", "Hawaii",
     "Illinois", "Indiana", "Louisiana", "Massachusetts", "Maryland", "Michigan",
     "Minnesota", "Missouri", "North Carolina", "New Mexico", "Nevada", "New York",
     "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Tennessee", "Texas", "Washington"],
))
CITY_ALIASES = {"cebu__philippines": {"cebu", "cebu_city"}}
BOUNDARY_NOTE = "GHSL urban-centre context; not population inside the cropped road graph."


def country_key(value):
    key = normalize_name(str(value))
    return COUNTRY_ALIASES.get(key, key)


def preparation_code_hash():
    return fingerprint({name: text_file_hash(Path(__file__).with_name(name))
                        for name in ["prepare_data.py", "data.py"]})


def text_file_hash(path):
    """Git normalizes text line endings between Windows and Colab/Linux."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def city_match_key(row):
    region = row["region"]
    if country_key(row["country"]) == "united_states":
        region = REGION_ALIASES.get(region, region)
    return (normalize_name(row["city"]), normalize_name(region), country_key(row["country"]))


def column_policy(source, column):
    if source == "city_quality_of_life.csv":
        if column in {"Rank", "Quality of Life Index", "Traffic Commute Time Index"}:
            return "excluded", "rank/traffic-derived information or composite containing commute time"
        if column in ECONOMIC_RESEARCH_FIELDS:
            return "research_only", "optional economic proxy; excluded from default X; source year unknown"
        if column == "City":
            return "matching_metadata", "qualified city identity only"
        return "excluded", "outside the road-graph question and the explicit context allowlist"
    if source == "worldcities.csv":
        if column == "population":
            return "excluded", "mixed urban/municipal population and unknown years; never substituted for GHSL"
        if column == "capital":
            return "excluded", "not needed for city verification; blank means not a capital"
        return "matching_metadata", "location/administrative verification only; not a predictor"
    if column == "Urban centre population (people) - 2025":
        return "optional_context", "people; GHSL 2025 urban-centre context, not map-footprint population"
    if column == "Urban centre area (km2) - 2025":
        return "derivation_metadata", "km2; denominator for population density; not a separate predictor"
    if column in GHS:
        return "matching_or_quality_metadata", "GHSL identity, country, aliases, or plausibility; not a predictor"
    return "excluded", "outside the initial context allowlist"


def missing_mask(series, column=""):
    markers = MISSING - {"na"} if column in {"iso2", "country_iso2"} else MISSING
    return series.astype(str).str.strip().str.casefold().isin(markers)


def numeric(series, *, positive=False, nonnegative=False, integer=False):
    """Parse missing markers and explicit thousands separators; never fill zero."""
    text = series.astype(str).str.strip().mask(missing_mask(series))
    grouped = text.str.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", na=False)
    text = text.where(~grouped, text.str.replace(",", "", regex=False))
    result = pd.to_numeric(text, errors="coerce").astype(float)
    valid = np.isfinite(result)
    if positive:
        valid &= result > 0
    if nonnegative:
        valid &= result >= 0
    if integer:
        valid &= result == np.floor(result)
    return result.where(valid)


def issue(issues, source, rows, column, reason):
    for index, value in rows.items():
        issues.append(dict(source=source, source_record=int(index) + 2,
                           column=column, value=str(value), reason=reason))


def unique_valid_ids(frame, column, source, issues):
    bad = frame[column].isna() | frame[column].duplicated(keep=False)
    issue(issues, source, frame.loc[bad, column], column, "missing/invalid or conflicting duplicate key; quarantined")
    return frame.loc[~bad].copy()


def read_source(path, audits, issues):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        headers = next(csv.reader(stream))
    if len(headers) != len(set(headers)):
        raise ValueError(f"Duplicate CSV headers: {path}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8-sig")
    raw = raw.apply(lambda col: col.str.strip())
    for column in raw:
        role, reason = column_policy(path.name, column)
        audits.append(dict(source=path.name, column=column, rows=len(raw),
            missing_markers=0 if column == "capital" else int(missing_mask(raw[column], column).sum()),
            numeric_values=int(numeric(raw[column]).notna().sum()),
            unique_values=int(raw[column].nunique()), role=role, reason=reason))
    duplicate = raw.duplicated(keep="first")
    issue(issues, path.name, raw.loc[duplicate].iloc[:, 0], "row", "identical duplicate row removed")
    return raw.loc[~duplicate].copy()


def clean_ghsl(raw, issues):
    missing = set(GHS) - set(raw)
    if missing:
        raise ValueError(f"Missing readable GHSL headers: {sorted(missing)}")
    result = raw[list(GHS)].rename(columns=GHS).copy()
    for column in ("ghsl_urban_centre_id", "population", "urban_area_km2"):
        values = numeric(result[column], positive=True, integer=column.endswith("_id"))
        issue(issues, "ghs_urban.csv", result.loc[values.isna(), column], column, "missing or invalid positive number")
        result[column] = values
    result = unique_valid_ids(result, "ghsl_urban_centre_id", "ghs_urban.csv", issues)
    result["ghsl_urban_centre_id"] = result.ghsl_urban_centre_id.astype("Int64")
    result["population_density_people_per_km2"] = result.population / result.urban_area_km2
    result["numeric_valid"] = np.isfinite(result[list(CONTEXT_FEATURES)]).all(axis=1) & result.urban_area_km2.gt(0)
    result["review_flags"] = ""
    for mask, note in [
        (result.population.lt(1000) | result.population.gt(100_000_000), "population outside 1,000..100,000,000 people"),
        (result.urban_area_km2.lt(1) | result.urban_area_km2.gt(100_000), "area outside 1..100,000 km2"),
        (result.population_density_people_per_km2.lt(10) | result.population_density_people_per_km2.gt(100_000), "density outside 10..100,000 people/km2"),
        (result.plausibility_rating.str.casefold().eq("low"), "GHSL plausibility rating Low"),
    ]:
        result.loc[mask, "review_flags"] += note + "; "
    result["reference_year"] = 2025
    return result.reset_index(drop=True)


def clean_world(raw, issues):
    columns = ["id", "city", "city_ascii", "country", "iso2", "iso3", "admin_name", "lat", "lng"]
    result = raw[columns].rename(columns={"id": "worldcity_id", "iso2": "country_iso2", "iso3": "country_iso3"}).copy()
    result["worldcity_id"] = numeric(result.worldcity_id, positive=True, integer=True)
    result = unique_valid_ids(result, "worldcity_id", "worldcities.csv", issues)
    result["worldcity_id"] = result.worldcity_id.astype("Int64")
    for column, limit in [("lat", 90), ("lng", 180)]:
        values = numeric(result[column])
        valid = values.between(-limit, limit)
        issue(issues, "worldcities.csv", result.loc[~valid, column], column, "missing/invalid coordinate; location quarantined")
        result[column] = values.where(valid)
    result["country_key"] = result.country.map(country_key)
    result["name_key"] = result.city.map(normalize_name)
    result["ascii_key"] = result.city_ascii.map(normalize_name)
    result["admin_key"] = result.admin_name.map(normalize_name)
    result["location_valid"] = result[["lat", "lng"]].notna().all(axis=1)
    return result.reset_index(drop=True)


def label_parts(label):
    identifier = city_identity(label)
    parts = [part.strip() for part in label.split(",")]
    return dict(city_id=identifier, city=parts[0], region=", ".join(parts[1:-1]), country=parts[-1])


def clean_quality(raw, issues):
    records = []
    for index, label in raw.City.items():
        try:
            records.append(dict(source_index=index, **label_parts(label)))
        except ValueError as exc:
            issue(issues, "city_quality_of_life.csv", pd.Series({index: label}), "City", str(exc))
    result = pd.DataFrame(records, columns=["source_index", "city_id", "city", "region", "country"]).set_index("source_index")
    result = unique_valid_ids(result, "city_id", "city_quality_of_life.csv", issues)
    for source, name in ECONOMIC_RESEARCH_FIELDS.items():
        result[name] = numeric(raw.loc[result.index, source], nonnegative=True)
        issue(issues, "city_quality_of_life.csv", raw.loc[result.index[result[name].isna()], source], source, "invalid research covariate")
    # These are optional research covariates only, never the default context X.
    result["reference_year"] = "unknown"
    return result.reset_index(drop=True)


def graph_metadata(path):
    ns = "{http://graphml.graphdrawing.org/xmlns}"
    keys, metadata, xs, ys = {}, {}, [], []
    edges = 0
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == ns + "key":
            keys[element.attrib["id"]] = (element.attrib.get("for"), element.attrib.get("attr.name"))
        elif element.tag == ns + "data":
            scope, name = keys.get(element.attrib.get("key"), (None, None))
            if scope == "graph":
                metadata[name] = element.text
        elif element.tag == ns + "node":
            attrs = {keys[d.attrib["key"]][1]: d.text for d in element.findall(ns + "data")}
            xs.append(float(attrs["x"]))
            ys.append(float(attrs["y"]))
            element.clear()
        elif element.tag == ns + "edge":
            edges += 1
            element.clear()
    if not edges or not xs or not np.isfinite(xs + ys).all():
        raise ValueError(f"Empty/invalid road graph: {path}")
    if not (-180 <= min(xs) <= max(xs) <= 180 and -90 <= min(ys) <= max(ys) <= 90):
        raise ValueError(f"Invalid geographic graph bounds: {path}")
    if "4326" not in metadata.get("crs", ""):
        raise ValueError(f"Expected EPSG:4326 graph: {path}")
    return dict(graph_city=metadata.get("city", ""), min_lon=min(xs), max_lon=max(xs),
                min_lat=min(ys), max_lat=max(ys), nodes=len(xs), edges=edges)


def in_bounds(lon, lat, city, buffer=0.05):
    return (np.isfinite([lon, lat]).all() and city["min_lon"] - buffer <= lon <= city["max_lon"] + buffer
            and city["min_lat"] - buffer <= lat <= city["max_lat"] + buffer)


def graph_manifest(root):
    labels = pd.read_csv(root / "traffic_index.csv", keep_default_na=False)
    if labels.City.duplicated().any():
        raise ValueError("Duplicate target cities; cannot align labels and graphs")
    records = []
    for number, row in enumerate(labels.to_dict("records"), start=1):
        city = label_parts(row["City"])
        path = (root / row["graph_file"]).resolve()
        if not path.is_relative_to(root.resolve()) or path.suffix != ".graphml" or path.stem != city["city_id"]:
            raise ValueError(f"Graph path/city ID mismatch: {row['City']}")
        target = float(row["Traffic Index"])
        if not np.isfinite(target) or target < 0:
            raise ValueError(f"Invalid Traffic Index: {row['City']}")
        geometry = graph_metadata(path)
        if city_identity(geometry["graph_city"]) != city["city_id"]:
            raise ValueError(f"Graph metadata and target disagree: {path}")
        records.append(dict(city, **geometry, graph_path=path.relative_to(root.resolve()).as_posix(),
            graph_sha256=file_hash(path), traffic_index=target))
        if number % 50 == 0:
            print(f"Validated graph/target alignment: {number}/{len(labels)} cities", flush=True)
    result = pd.DataFrame(records).sort_values("city_id").reset_index(drop=True)
    if result.city_id.duplicated().any() or result.graph_path.duplicated().any():
        raise ValueError("Multiple labels resolve to the same graph/city")
    return result


def match_world(city, world):
    names = CITY_ALIASES.get(city["city_id"], {normalize_name(city["city"])})
    candidates = world[(world.country_key == country_key(city["country"]))
                       & (world.name_key.isin(names) | world.ascii_key.isin(names))].copy()
    if city["region"]:
        region = REGION_ALIASES.get(city["region"], city["region"]) if country_key(city["country"]) == "united_states" else city["region"]
        candidates = candidates[candidates.admin_key == normalize_name(region)]
    local = candidates[candidates.apply(lambda row: in_bounds(row.lng, row.lat, city), axis=1)] if len(candidates) else candidates
    # A unique qualified city can have an administrative point outside the crop.
    # Retain its ID as metadata with a warning, never treat it as an urban point.
    selected = local if len(local) else candidates
    if len(selected) != 1:
        return None, "ambiguous" if len(selected) > 1 else "unmatched", candidates
    row = selected.iloc[0]
    return row, "matched" if in_bounds(row.lng, row.lat, city) else "point_outside_crop", candidates


def match_tables(manifest, world, ghsl, quality, reviewed, ghsl_sha):
    if reviewed.city_id.duplicated().any():
        raise ValueError("Duplicate city IDs in reviewed GHSL matches")
    reviewed = reviewed.set_index("city_id")
    ghsl_by_id = ghsl.set_index("ghsl_urban_centre_id")
    quality_keys = {}
    for record in quality.to_dict("records"):
        quality_keys.setdefault(city_match_key(record), []).append(record["city_id"])
    ghsl_names = {}
    for record in ghsl.to_dict("records"):
        names = {normalize_name(name.strip()) for name in (record["urban_centre_name"] + ";" + record["city_names"]).split(";")}
        for nation in {country_key(record["country"]), country_key(record["un_country"])}:
            for name in names - {""}:
                ghsl_names.setdefault((nation, name), []).append(record)
    records, candidates = [], []
    for city in manifest.to_dict("records"):
        row = dict(city, worldcity_id=pd.NA, world_match_status="unmatched",
                   ghsl_urban_centre_id=pd.NA, ghsl_match_status="needs_review",
                   population=np.nan, urban_area_km2=np.nan, population_density_people_per_km2=np.nan,
                   context_eligible=False, context_exclusion="No reviewed geographic GHSL match",
                   quality_match=len(quality_keys.get(city_match_key(city), [])) == 1, context_boundary_note=BOUNDARY_NOTE)
        links = quality_keys.get(city_match_key(city), [])
        row["quality_source_city_id"] = links[0] if len(links) == 1 else ""
        place, status, options = match_world(city, world)
        row["world_match_status"] = status
        if place is not None:
            row.update(worldcity_id=place.worldcity_id, world_lat=place.lat, world_lon=place.lng,
                       world_admin_name=place.admin_name)
        for option in options.to_dict("records"):
            candidates.append(dict(city_id=city["city_id"], source="worldcities", candidate_id=option["worldcity_id"],
                candidate_name=option["city"], country=option["country"], status=status,
                evidence="country + exact/reviewed name + supplied region; map bounds checked"))
        approval = reviewed.loc[city["city_id"]] if city["city_id"] in reviewed.index else None
        identifier = str(approval.ghsl_urban_centre_id).strip() if approval is not None else ""
        if identifier:
            gid = int(identifier)
            if approval.ghsl_source_sha256 != ghsl_sha:
                row["context_exclusion"] = "Reviewed match belongs to a different GHSL source; re-review geography"
            elif gid not in ghsl_by_id.index:
                row["context_exclusion"] = "Reviewed GHSL ID missing/invalid/duplicated in cleaned table"
            else:
                context = ghsl_by_id.loc[gid]
                country_ok = country_key(city["country"]) in {country_key(context.country), country_key(context.un_country)}
                location_ok = in_bounds(float(approval.verification_lon), float(approval.verification_lat), city)
                geometry_hash = str(approval.geometry_source_sha256)
                evidence_ok = bool(str(approval.evidence).strip()) and len(geometry_hash) == 64 and all(c in "0123456789abcdef" for c in geometry_hash)
                if country_ok and location_ok and evidence_ok:
                    row.update(ghsl_urban_centre_id=gid, ghsl_name=context.urban_centre_name,
                        ghsl_match_status="reviewed_geographic_match", population=context.population,
                        urban_area_km2=context.urban_area_km2,
                        population_density_people_per_km2=context.population_density_people_per_km2,
                        context_eligible=bool(context.numeric_valid and not context.review_flags),
                        context_exclusion="" if context.numeric_valid and not context.review_flags else "Invalid numbers or review flags: " + context.review_flags)
                else:
                    row["context_exclusion"] = "Reviewed match fails current country, crop-location or evidence check"
        elif approval is not None:
            row["context_exclusion"] = str(approval.evidence)
        if not row["context_eligible"]:
            name = normalize_name(city["city"])
            for option in ghsl_names.get((country_key(city["country"]), name), []):
                candidates.append(dict(city_id=city["city_id"], source="ghsl", candidate_id=option["ghsl_urban_centre_id"],
                    candidate_name=option["urban_centre_name"], country=option["country"], status="unverified_name_candidate",
                    evidence="Exact name + country only; no current polygon available; NOT accepted"))
        records.append(row)
    result = pd.DataFrame(records)
    for name in ["worldcity_id", "ghsl_urban_centre_id"]:
        result[name] = result[name].astype("Int64")
    return result, pd.DataFrame(candidates)


def combine_groups(manifest, metro_groups):
    """Union existing metro groups and shared GHSL centres transitively."""
    if metro_groups.city_id.duplicated().any():
        raise ValueError("Duplicate metropolitan group assignments")
    parent = {city: city for city in manifest.city_id}
    def find(city):
        while parent[city] != city:
            parent[city] = parent[parent[city]]
            city = parent[city]
        return city
    def join(cities):
        cities = list(cities)
        if cities:
            first = find(cities[0])
            for city in cities[1:]:
                parent[find(city)] = first
    for _, group in metro_groups[metro_groups.city_id.isin(parent)].groupby("split_group"):
        join(group.city_id)
    for _, group in manifest.dropna(subset=["ghsl_urban_centre_id"]).groupby("ghsl_urban_centre_id"):
        join(group.city_id)
    members = {}
    for city in manifest.city_id:
        members.setdefault(find(city), []).append(city)
    group_names = {root: min(cities) for root, cities in members.items()}
    result = manifest.copy()
    result["split_group"] = [group_names[find(city)] for city in manifest.city_id]
    for _, group in result.dropna(subset=["ghsl_urban_centre_id"]).groupby("ghsl_urban_centre_id"):
        if group.split_group.nunique() != 1:
            raise ValueError("Shared GHSL centre crosses geographic groups")
    return result


def split_conflicts(manifest, splits):
    if splits.city_id.duplicated().any() or set(manifest.city_id) != set(splits.city_id):
        raise ValueError("Saved split cities do not match the graph manifest exactly")
    joined = manifest[["city_id", "split_group"]].merge(splits, on="city_id", validate="one_to_one")
    bad_groups = {name for name, group in joined.groupby("split_group")
                  if group.partition.nunique() > 1 or group.loc[group.partition == "development", "fold"].nunique() > 1}
    return joined[joined.split_group.isin(bad_groups)]


def context_feature_matrix(manifest, columns=None):
    """Explicit allowlist: identifiers, survey indices and the target cannot enter X."""
    columns = list(CONTEXT_FEATURES if columns is None else columns)
    if not columns or len(columns) != len(set(columns)) or not set(columns).issubset(CONTEXT_FEATURES):
        raise ValueError(f"Only these context predictors are allowed: {CONTEXT_FEATURES}")
    if not manifest.context_eligible.eq(True).all():
        raise ValueError("Some cities lack valid reviewed context; select the explicit complete-case cohort first")
    if manifest.city_id.duplicated().any():
        raise ValueError("Duplicate city IDs in the context feature cohort")
    features = manifest.loc[:, columns].astype(float).copy()
    if not np.isfinite(features.to_numpy()).all() or (features <= 0).any().any():
        raise ValueError("Missing, invalid or nonpositive context features; no zero filling or implicit imputation")
    features.index = pd.Index(manifest.city_id, name="city_id")
    return features


def organize_sources(root):
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    if raw.is_symlink() or (hasattr(raw, "is_junction") and raw.is_junction()):
        raise ValueError("raw/ must be a real directory inside the dataset")
    for name in SOURCE_FILES:
        source, target = root / name, raw / name
        for path in (source, target):
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Source path leaves the dataset directory: {path}")
        if source.exists():
            if target.exists() and file_hash(source) != file_hash(target):
                raise ValueError(f"Two different copies of {name}; resolve explicitly without overwriting raw data")
            if target.exists():
                source.unlink()  # Byte-identical redundant copy only.
            else:
                source.rename(target)
        if not target.is_file():
            raise FileNotFoundError(f"Put {name} in {raw}")
    return raw


def remove_generated_tree(path, root):
    if (path.resolve().parent != root.resolve() or not path.name.startswith(".processed_") or path.is_symlink()
            or (hasattr(path, "is_junction") and path.is_junction())):
        raise ValueError(f"Unsafe generated-output deletion: {path}")
    def readonly(function, name, error):
        candidate = Path(name)
        if not isinstance(error, PermissionError) or not candidate.resolve().is_relative_to(path.resolve()):
            raise error
        candidate.chmod(candidate.stat().st_mode | stat.S_IWUSR)
        function(name)
    shutil.rmtree(path, onexc=readonly)


def feature_schema():
    return dict(version=VERSION, target="traffic_index", target_units="original Traffic Index units",
        graph_only="All validated graph/target rows; no numeric context required",
        context_features=[dict(name="population", units="people", source="ghs_urban.csv", header=list(GHS)[6], year=2025),
            dict(name="population_density_people_per_km2", units="people/km2", formula="population / urban_area_km2", year=2025)],
        excluded_predictors=["traffic_index", "Rank", "Quality of Life Index", "Traffic Commute Time Index",
            "city_id", "city", "country", "region", "worldcity_id", "ghsl_urban_centre_id", "coordinates", "matching flags"],
        economic_covariates="Cleaned separately for future research; not in the default feature allowlist",
        missing_road_density="No road length or road density in the supplied GHSL CSV; none invented",
        preprocessing="No fitted preprocessing. Fit log1p/scaling or optional imputation inside training folds only.",
        boundary_note=BOUNDARY_NOTE, temporal_note="GHSL reference year 2025; traffic/quality/worldcities source editions not established")


def verify_prepared(root, config_dir=PROJECT / "configs"):
    out = root / "processed"
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    if meta["version"] != VERSION or meta["code_sha256"] != preparation_code_hash():
        raise ValueError("Stale preparation code/schema; rerun preparation with --rebuild")
    for name, digest in meta["configs"].items():
        path = Path(config_dir) / name
        if not path.is_file() or text_file_hash(path) != digest:
            raise ValueError(f"Stale matching/group configuration: {name}; review and rerun with --rebuild")
    for name, digest in meta["inputs"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or file_hash(path) != digest:
            raise ValueError(f"Stale or changed input: {name}; review data, then rerun with --rebuild")
    for name, digest in meta["files"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()) or not path.is_file() or file_hash(path) != digest:
            raise ValueError(f"Modified/incomplete prepared artifact: {name}; rerun with --rebuild")
    return meta


def load_prepared_dataset(dataset_root, config_dir=PROJECT / "configs"):
    """Load graph/target/context rows after fingerprint checks, ordered by city ID."""
    root = Path(dataset_root).resolve()
    verify_prepared(root, config_dir)
    result = pd.read_csv(root / "processed/city_manifest.csv", keep_default_na=False,
                         dtype={"worldcity_id": "Int64", "ghsl_urban_centre_id": "Int64"}, na_values={"worldcity_id": [""], "ghsl_urban_centre_id": [""]})
    for column in ["population", "urban_area_km2", "population_density_people_per_km2"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result.city_id.duplicated().any() or not result.city_id.is_monotonic_increasing:
        raise ValueError("Prepared manifest city order/uniqueness is invalid")
    return result


def prepare(dataset_root, config_dir=PROJECT / "configs", rebuild=False, legacy_splits=None):
    root, configs = Path(dataset_root).resolve(), Path(config_dir).resolve()
    raw = organize_sources(root)
    reviewed_path = configs / "metadata_matches.csv"
    groups_path = configs / "metro_groups.csv"
    config_hashes = {p.name: text_file_hash(p) for p in [reviewed_path, groups_path]}
    out = root / "processed"
    if out.is_symlink() or (hasattr(out, "is_junction") and out.is_junction()):
        raise ValueError("processed/ must be a real directory inside the dataset")
    if out.exists() and not rebuild:
        meta = verify_prepared(root, configs)
        if meta["configs"] != config_hashes:
            raise ValueError("Matching/group configuration changed; review it and rerun with --rebuild")
        if legacy_splits and meta.get("legacy_splits_sha256") != file_hash(legacy_splits):
            raise ValueError("Saved split audit input changed; rerun with --rebuild")
        return load_prepared_dataset(root, configs)
    columns, issues = [], []
    print("Auditing source CSVs and validating graph/target alignment...", flush=True)
    frames = {name: read_source(raw / name, columns, issues) for name in SOURCE_FILES}
    ghsl = clean_ghsl(frames["ghs_urban.csv"], issues)
    world = clean_world(frames["worldcities.csv"], issues)
    quality = clean_quality(frames["city_quality_of_life.csv"], issues)
    manifest = graph_manifest(root)
    inputs = {str(p.relative_to(root).as_posix()): file_hash(p) for p in [root / "traffic_index.csv", *(raw / n for n in SOURCE_FILES)]}
    inputs.update(dict(zip(manifest.graph_path, manifest.graph_sha256)))
    reviewed = pd.read_csv(reviewed_path, dtype=str, keep_default_na=False)
    manifest, candidates = match_tables(manifest, world, ghsl, quality, reviewed, inputs["raw/ghs_urban.csv"])
    manifest = combine_groups(manifest, pd.read_csv(groups_path, keep_default_na=False))
    complete = manifest[manifest.context_eligible].copy()
    features = context_feature_matrix(complete).reset_index()
    conflicts = pd.DataFrame(columns=["city_id", "split_group", "partition", "fold"])
    if legacy_splits:
        conflicts = split_conflicts(manifest, pd.read_csv(legacy_splits))
    stage = Path(tempfile.mkdtemp(prefix=".processed_", dir=root))
    try:
        reports = stage / "reports"
        reports.mkdir()
        world_export = world.drop(columns=["country_key", "name_key", "ascii_key", "admin_key"])
        for name, frame in [("ghs_urban.csv", ghsl), ("worldcities.csv", world_export),
                            ("city_quality_of_life.csv", quality), ("city_manifest.csv", manifest), ("context_features.csv", features)]:
            frame.to_csv(stage / name, index=False)
        pd.DataFrame(columns).to_csv(reports / "column_audit.csv", index=False)
        pd.DataFrame(issues, columns=["source", "source_record", "column", "value", "reason"]).to_csv(reports / "issues.csv", index=False)
        candidates.to_csv(reports / "matching_candidates.csv", index=False)
        manifest.loc[~manifest.context_eligible | ~manifest.quality_match | manifest.world_match_status.ne("matched")].to_csv(reports / "matching_review.csv", index=False)
        shared = manifest[manifest.ghsl_urban_centre_id.notna() & manifest.ghsl_urban_centre_id.duplicated(keep=False)]
        shared.to_csv(reports / "shared_urban_centres.csv", index=False)
        conflicts.to_csv(reports / "split_conflicts.csv", index=False)
        for path in (reviewed_path, groups_path):
            shutil.copyfile(path, reports / path.name)
        if legacy_splits:
            shutil.copyfile(legacy_splits, reports / "original_splits.csv")
        schema = feature_schema()
        write_json(stage / "feature_schema.json", schema)
        audit = dict(graph_cities=len(manifest), groups=int(manifest.split_group.nunique()),
            raw_rows={name: next(item["rows"] for item in columns if item["source"] == name) for name in SOURCE_FILES},
            identical_duplicate_rows_removed={name: next(item["rows"] for item in columns if item["source"] == name) - len(frame)
                                             for name, frame in frames.items()},
            clean_rows={"ghs_urban": len(ghsl), "worldcities": len(world), "city_quality_of_life": len(quality)},
            quality_matches=int(manifest.quality_match.sum()), world_matches=manifest.world_match_status.value_counts().to_dict(),
            reviewed_context_matches=int(manifest.ghsl_urban_centre_id.notna().sum()), context_complete_cities=len(complete),
            graph_only_exclusions=0, context_exclusions=int((~manifest.context_eligible).sum()),
            context_exclusion_reasons=manifest.loc[~manifest.context_eligible, "context_exclusion"].value_counts().to_dict(),
            shared_urban_centres=int(shared.ghsl_urban_centre_id.nunique()),
            historical_splits_checked=bool(legacy_splits), split_conflict_cities=len(conflicts),
            iso2_NA_preserved=int(world.country_iso2.eq("NA").sum()),
            world_population_missing=int(missing_mask(frames["worldcities.csv"].population).sum()),
            world_population_nonpositive=int(numeric(frames["worldcities.csv"].population).le(0).sum()),
            world_repeated_country_city_rows=int(frames["worldcities.csv"].duplicated(["country", "city"], keep=False).sum()),
            ghsl_rows_with_review_flags=int(ghsl.review_flags.ne("").sum()),
            invalid_ghsl_numeric_rows=int((~ghsl.numeric_valid).sum()),
            traffic_index_range=[float(manifest.traffic_index.min()), float(manifest.traffic_index.max())],
            repeated_ghsl_country_name_rows=int(frames["ghs_urban.csv"].duplicated(["Country name (GADM) - 2025", "Urban centre main name - 2025"], keep=False).sum()),
            quality_zero_cities=frames["city_quality_of_life.csv"].loc[numeric(frames["city_quality_of_life.csv"].get("Quality of Life Index", pd.Series("", index=frames["city_quality_of_life.csv"].index))).eq(0), "City"].tolist(),
            quality_zero_note="Zeros in the excluded composite are preserved; the provider formula permits zero. No imputation.",
            feature_policy=schema, notes=["No new evaluation splits, model training, global scaling, imputation or target-correlation feature selection.",
                "Current GHSL CSV has no polygons: only recorded geographic matches for this exact source are accepted.",
                "Worldcities population is excluded: mixed urban/municipal scope and unknown reference years."])
        write_json(reports / "audit.json", audit)
        files = {p.relative_to(stage).as_posix(): file_hash(p) for p in stage.rglob("*") if p.is_file()}
        write_json(stage / "metadata.json", dict(version=VERSION, code_sha256=preparation_code_hash(),
            inputs=inputs, configs=config_hashes, files=files,
            fingerprint_policy="raw sources/graphs/outputs: exact bytes; source code/configs: UTF-8 text with normalized newlines",
            legacy_splits_sha256=file_hash(legacy_splits) if legacy_splits else None,
            packages={"pandas": pd.__version__, "numpy": np.__version__}))
        if out.exists():
            if not (out / "metadata.json").is_file():
                raise ValueError("processed/ is not a recognized prepared dataset; refusing to overwrite it")
            previous = root / (stage.name + "_previous")
            out.rename(previous)
            try:
                stage.rename(out)
            except BaseException:
                previous.rename(out)
                raise
            remove_generated_tree(previous, root)
        else:
            stage.rename(out)
    finally:
        if stage.exists():
            remove_generated_tree(stage, root)
    print(f"Prepared {len(manifest)} graph cities; {len(complete)} have reviewed complete context; {len(conflicts)} saved-split conflicts.")
    return load_prepared_dataset(root, configs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--config-dir", type=Path, default=PROJECT / "configs")
    parser.add_argument("--legacy-splits", type=Path, help="Optional original saved splits to audit; never modified")
    parser.add_argument("--rebuild", action="store_true", help="Replace only generated processed/ outputs after successful validation")
    args = parser.parse_args()
    prepare(args.dataset_root, args.config_dir, args.rebuild, args.legacy_splits)


if __name__ == "__main__":
    main()
