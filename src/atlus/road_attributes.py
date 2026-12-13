"""Conservative observed-attribute summaries; no assumed lane counts or speeds."""

import ast
import json
import re
from pathlib import Path

import numpy as np

from .data import city_identity, file_hash, fingerprint, write_json
from .graph_cleaning import clean_graph, load_graph
from .graph_data import graph_arrays
from .graph_statistics import extraction_versions

CITY_COVERAGE = .5
COHORT_COVERAGE = .7
FAMILIES = {"lanes": ("lanes_coverage", "mean_lanes", "known_lane_km"),
            "speed": ("speed_coverage", "mean_nominal_speed_kmh")}
EXTRA_COLUMNS = tuple(n for names in FAMILIES.values() for n in names)
LOG_EXTRA = ("mean_lanes", "known_lane_km", "mean_nominal_speed_kmh")


def schema():
    return dict(version=1, city_coverage=CITY_COVERAGE, cohort_coverage=COHORT_COVERAGE,
        families={name: list(columns) for name, columns in FAMILIES.items()}, rules="Physical segments from existing conservative reciprocal pairing. Every directed member must have the same unambiguous positive scalar value. Unknown/conflicting/multi-valued tags stay missing. Numeric speeds mean km/h; mph * 1.609344. Integer lane counts only.",
        formulas={"lanes_coverage": "known physical length / total physical length",
            "speed_coverage": "known physical length / total physical length",
            "mean_lanes": "sum(known segment km * observed lanes) / known segment km; missing below 50% coverage",
            "known_lane_km": "sum(known segment km * observed lanes); partial observed lane-km, missing below 50% coverage; not whole-network capacity",
            "mean_nominal_speed_kmh": "length-weighted observed nominal speed; missing below 50% coverage; not measured travel speed"},
        activation="Include a family only if at least 70% of cities have >=50% length coverage, independently of targets. No free-flow/congestion estimate is manufactured.")


def implementation_hash():
    return fingerprint({n: Path(__file__).with_name(n).read_text(encoding="utf-8")
                        for n in ("road_attributes.py", "graph_cleaning.py", "graph_data.py", "data.py")})


def scalar_tag(value, speed=False):
    """Accept agreeing scalar lists, reject ambiguous lane/speed alternatives."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
    if isinstance(value, (list, tuple)):
        parsed = [scalar_tag(v, speed) for v in value]
        return parsed[0] if parsed and None not in parsed and len(set(parsed)) == 1 else None
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?\s*", str(value), flags=re.I)
    if not match:
        return None
    number, unit = float(match[1]), (match[2] or "").lower()
    if number <= 0 or not np.isfinite(number) or (not speed and (unit or not number.is_integer())):
        return None
    return number * 1.609344 if speed and unit == "mph" else number


def extract_attributes(path, city_id=None):
    graph_arrays(path)  # Existing strict observed-length/coordinate/road-scope validation.
    raw = load_graph(path)
    identity = raw.graph.get("city")
    if city_id is not None and identity and city_identity(identity) != city_id:
        raise ValueError("Graph city metadata differs from the prepared identity")
    _, physical, audit, events, _ = clean_graph(raw)
    members = {f"{u}|{v}|{key}": data for u, v, key, data in raw.edges(keys=True, data=True)}
    total = sum(d["length"] for _, _, d in physical.edges(data=True))
    known = {name: [] for name in FAMILIES}
    unknown = {name: 0 for name in FAMILIES}
    examples = {name: [] for name in FAMILIES}
    for _, _, edge in physical.edges(data=True):
        for family, tag in (("lanes", "lanes"), ("speed", "maxspeed")):
            source = [members[k].get(tag) for k in json.loads(edge["directed_members"])]
            values = [scalar_tag(v, speed=family == "speed") for v in source]
            if values and None not in values and len(set(values)) == 1:
                known[family].append((float(edge["length"]), values[0]))
            else:
                unknown[family] += 1
                if len(examples[family]) < 5:
                    examples[family].append(str(source))
    features = {}
    for family, columns in FAMILIES.items():
        length = sum(n for n, _ in known[family])
        coverage = length / total
        features[columns[0]] = coverage
        features[columns[1]] = sum(n * v for n, v in known[family]) / length if coverage >= CITY_COVERAGE else None
        if family == "lanes":
            features["known_lane_km"] = sum(n * v for n, v in known[family]) / 1000 if coverage >= CITY_COVERAGE else None
    review = dict(city_id=city_id, identity="matched" if identity else "metadata absent; filename/prepared hashes checked",
        nodes=raw.number_of_nodes(), directed_edges=raw.number_of_edges(), physical_segments=physical.number_of_edges(),
        physical_length_km=total / 1000, graph_bounds=audit["graph_bounds"], quality_status=audit["quality_status"],
        geometry_review_events=len(events), source_date=audit["source_created_date"], unknown_segments=unknown,
        unknown_examples=examples, note="Coverage is the supplied crop; no official city boundary or demand measurement is available")
    return dict(features=features, audit=review)


def cached_attributes(path, city_id, digest, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    config = dict(city_id=city_id, graph_sha256=digest, schema=schema(), implementation=implementation_hash(), packages=extraction_versions())
    if file_hash(path) != digest:
        raise ValueError(f"Changed graph: {city_id}")
    payload, metadata = cache / f"{city_id}.json", cache / f"{city_id}.meta.json"
    if payload.exists() or metadata.exists():
        if not payload.exists() or not metadata.exists():
            raise ValueError("Incomplete attribute cache; use a fresh cache")
        saved = json.loads(metadata.read_text())
        if saved["config"] != config or saved["sha256"] != file_hash(payload):
            raise ValueError("Stale/modified attribute cache")
        return json.loads(payload.read_text())
    result = extract_attributes(path, city_id)
    write_json(payload, result)
    write_json(metadata, dict(config=config, sha256=file_hash(payload)))
    return result


def eligible_families(frame):
    decisions, columns = [], []
    for family, names in FAMILIES.items():
        fraction = float(frame[names[0]].ge(CITY_COVERAGE).mean())
        active = fraction >= COHORT_COVERAGE
        decisions.append(dict(family=family, adequate_city_fraction=fraction, active=active,
                              reason="coverage rule passed" if active else "insufficient observed coverage; family skipped"))
        if active:
            columns.extend(names)
    return decisions, columns
