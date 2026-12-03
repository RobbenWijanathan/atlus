"""Create the simple graph dataset: python prepare_dataset.py.

Requires osmnx, pandas, and pyproj. Keeps motorway, trunk, primary, secondary,
and their link roads. Crops existing graphs to a city-centre box extending
10 km in each direction. This is a centre sample, not an official urban polygon;
original graphs may cover less of the box. No new roads are downloaded.

After ALL graphs have been prepared and reloaded, replaces dataset/ with only:
    roads/<qualified_city>.graphml
    traffic_index.csv  (City, Traffic Index, graph_file)
Other dataset contents are deleted, as requested. Source code is left alone.
"""

import argparse
import ast
import math
from pathlib import Path
import re
import shutil
import stat
import tempfile
import unicodedata
import uuid

import osmnx as ox
import pandas as pd
from pyproj import CRS, Geod


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
HALF_WIDTH_KM = 10
MAIN_ROADS = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
}
# Existing graph folders with homonymous cities in the label table.
CITY_OVERRIDES = {
    "london": ("London, United Kingdom", (-1.0, 50.0, 1.0, 52.5)),
    "vancouver": ("Vancouver, Canada", (-124.0, 48.0, -122.0, 50.0)),
    "san_jose": ("San Jose, CA, United States", (-123.0, 36.0, -121.0, 38.5)),
}
# Full label -> (longitude, latitude, evidence). The worldcities Anchorage point
# (61.1508, -149.1091) is in the broad municipality, away from downtown roads.
# Alaska's community profile gives this point for the built-up city instead.
CENTRE_OVERRIDES = {
    "Anchorage, AK, United States": (
        -149.9003, 61.2181,
        "Alaska DCRA Anchorage community profile, reproduced in the Spenard plan: "
        "https://dec.alaska.gov/media/4674/2014-spenardareawidepacp1.pdf",
    ),
}


def normal(value):
    value = unicodedata.normalize("NFKD", str(value))
    value = value.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def country(value):
    value = normal(value)
    return {
        "hong_kong_china": "china", "hong_kong": "china",
        "czech_republic": "czechia", "turkiye": "turkey",
    }.get(value, value)


def main_road(value):
    if isinstance(value, str) and value.startswith("["):
        value = ast.literal_eval(value)
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return any(str(item) in MAIN_ROADS for item in values)


def is_link(path):
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def check_workspace_directory(path):
    if is_link(path) or path.resolve().parent != ROOT:
        raise RuntimeError(f"Refusing to move or delete a directory outside this repository: {path}")


def remove_workspace_tree(path):
    """Delete only our temporary folders; handle OneDrive read-only attributes."""
    check_workspace_directory(path)
    if not path.name.startswith(("atlus_dataset_", "atlus_old_dataset_")):
        raise RuntimeError(f"Refusing to remove a non-temporary directory: {path}")
    resolved_root = path.resolve()

    def retry_readonly(function, failed_path, exception):
        target = Path(failed_path)
        if (not isinstance(exception, PermissionError) or is_link(target)
                or not target.resolve().is_relative_to(resolved_root)):
            raise exception
        target.chmod(target.stat().st_mode | stat.S_IWUSR)
        function(failed_path)

    shutil.rmtree(path, onexc=retry_readonly)


def crop_main_roads(graph, lon, lat, geod):
    """Keep main-road edges with both nodes in the fixed city-centre box."""
    distance = HALF_WIDTH_KM * 1000
    west = geod.fwd(lon, lat, 270, distance)[0]
    east = geod.fwd(lon, lat, 90, distance)[0]
    south = geod.fwd(lon, lat, 180, distance)[1]
    north = geod.fwd(lon, lat, 0, distance)[1]
    if not west < east:
        raise ValueError("City-centre box crosses the date line and needs review")
    keep = [(u, v, key) for u, v, key, attrs in graph.edges(keys=True, data=True)
            if main_road(attrs.get("highway"))]
    graph = graph.edge_subgraph(keep).copy()
    if not graph.number_of_edges():
        raise ValueError("No main roads in the original graph")
    graph = ox.truncate.truncate_graph_bbox(
        graph, (west, south, east, north), truncate_by_edge=False,
    )
    if not graph.number_of_edges():
        raise ValueError("Empty city-centre crop; check the centre point and source coverage")
    return graph


def prepare_graph(path, labels, places, destination, geod):
    folder = normal(path.parent.name)
    candidates = [city for city in labels.City if normal(city.split(",")[0]) == folder]
    if folder in CITY_OVERRIDES:
        expected, _ = CITY_OVERRIDES[folder]
        candidates = [city for city in candidates if city == expected]
    if len(candidates) != 1:
        raise ValueError(f"City matching needs review: {path.name}: {candidates}")
    city = candidates[0]
    target = float(labels.loc[labels.City == city, "Traffic Index"].item())
    if not math.isfinite(target):
        raise ValueError(f"Invalid Traffic Index: {city}")

    graph = ox.load_graphml(path)
    if not graph.number_of_edges() or not CRS.from_user_input(graph.graph["crs"]).equals(CRS.from_epsg(4326)):
        raise ValueError(f"Expected a nonempty road graph in EPSG:4326: {city}")
    xs = [float(attrs["x"]) for _, attrs in graph.nodes(data=True)]
    ys = [float(attrs["y"]) for _, attrs in graph.nodes(data=True)]
    if not all(math.isfinite(value) for value in xs + ys):
        raise ValueError(f"Invalid graph coordinates: {city}")
    midpoint = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    if folder in CITY_OVERRIDES:
        _, (west, south, east, north) = CITY_OVERRIDES[folder]
        if not (west <= midpoint[0] <= east and south <= midpoint[1] <= north):
            raise ValueError(f"Graph location disagrees with the reviewed city override: {city}")

    options = places[
        (places.country_key == country(city.split(",")[-1]))
        & ((places.city_key == folder) | (places.ascii_key == folder))
        & places.lng.between(min(xs) - 0.05, max(xs) + 0.05)
        & places.lat.between(min(ys) - 0.05, max(ys) + 0.05)
    ]
    if city in CENTRE_OVERRIDES:
        lon, lat, evidence = CENTRE_OVERRIDES[city]
        if not (min(xs) <= lon <= max(xs) and min(ys) <= lat <= max(ys)):
            raise ValueError(f"Reviewed centre is outside the original graph extent: {city}")
        centre_source = "reviewed urban-centre override: " + evidence
        print(f"  Reviewed centre: {city}", flush=True)
    elif len(options) == 1:
        lon, lat = float(options.iloc[0].lng), float(options.iloc[0].lat)
        centre_source = "country-qualified worldcities point within original graph extent"
    else:
        lon, lat = midpoint
        centre_source = "original graph bounding-box midpoint; city point unavailable or ambiguous"
        print(f"  Centre fallback: {city}", flush=True)

    graph = crop_main_roads(graph, lon, lat, geod)
    graph.graph.update(
        city=city, crop_centre_lon=lon, crop_centre_lat=lat,
        crop_centre_source=centre_source, crop_half_width_km=HALF_WIDTH_KM,
        crop_policy="city-centre box; retain nodes inside box; original coverage may be smaller",
        road_scope="motorway, trunk, primary, secondary, and their link roads",
    )
    filename = "__".join(normal(part) for part in city.split(",")) + ".graphml"
    output = destination / filename
    if output.exists():
        raise ValueError(f"Duplicate graph destination: {city}")
    ox.save_graphml(graph, output)
    restored = ox.load_graphml(output)
    if (restored.number_of_nodes(), restored.number_of_edges()) != (graph.number_of_nodes(), graph.number_of_edges()):
        raise ValueError(f"Saved graph does not match the prepared graph: {city}")
    if not all(main_road(attrs.get("highway")) for _, _, attrs in restored.edges(data=True)):
        raise ValueError(f"Unexpected road classes after saving: {city}")
    return {"City": city, "Traffic Index": target, "graph_file": "roads/" + filename}


def main(check_only=False):
    check_workspace_directory(DATA)
    if not DATA.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {DATA}")
    if (DATA / "roads").exists() or (DATA / "traffic_index.csv").exists():
        raise RuntimeError("Simplified dataset already exists. No files changed.")
    source = DATA / "city_visuals" / "osm_city_data"
    paths = sorted(source.glob("*/*_roads.graphml"))
    if not paths:
        raise FileNotFoundError(f"No existing graphs found: {source}")
    if any(not path.resolve().is_relative_to(DATA.resolve()) for path in paths):
        raise RuntimeError("A source graph points outside dataset/; no files changed.")
    labels = pd.read_csv(DATA / "city_quality" / "city_traffic.csv", usecols=["City", "Traffic Index"])
    if labels.City.isna().any() or labels.City.duplicated().any():
        raise ValueError("Missing or duplicate full city names; no files changed.")
    labels["Traffic Index"] = pd.to_numeric(labels["Traffic Index"], errors="raise")
    places = pd.read_csv(DATA / "city_master" / "worldcities.csv",
                         usecols=["city", "city_ascii", "country", "lat", "lng"])
    places["country_key"] = places.country.map(country)
    places["city_key"] = places.city.map(normal)
    places["ascii_key"] = places.city_ascii.map(normal)
    places["lat"] = pd.to_numeric(places.lat, errors="coerce")
    places["lng"] = pd.to_numeric(places.lng, errors="coerce")
    staging = Path(tempfile.mkdtemp(prefix="atlus_dataset_", dir=ROOT))
    try:
        roads = staging / "roads"
        roads.mkdir()
        records, used, failures = [], set(), []
        geod = Geod(ellps="WGS84")
        for path in paths:
            try:
                record = prepare_graph(path, labels, places, roads, geod)
            except ValueError as exc:
                failures.append(f"{path.parent.name}: {exc}")
                print(f"Needs review: {failures[-1]}", flush=True)
                continue
            if record["City"] in used:
                raise ValueError(f"Duplicate matched city: {record['City']}")
            records.append(record)
            used.add(record["City"])
            print(f"Prepared {len(records)}/{len(paths)}: {record['City']}", flush=True)
        if failures:
            raise ValueError("Source datasets preserved. Review these cities before cleanup:\n"
                             + "\n".join(failures))
        table = pd.DataFrame(records).sort_values("City")
        table.to_csv(staging / "traffic_index.csv", index=False)
        restored = pd.read_csv(staging / "traffic_index.csv")
        if len(restored) != len(paths) or restored.City.duplicated().any():
            raise ValueError("Saved labels failed validation; source data preserved.")
        for relative in restored.graph_file:
            if not (staging / relative).is_file():
                raise ValueError(f"Saved label has no graph: {relative}")
        if check_only:
            print(f"Check passed: {len(table)} graphs and labels verified; dataset/ unchanged.")
            return

        # Install complete directories; roll back if installation fails. Verify
        # resolved recursive-move/delete targets remain inside this repository.
        backup = ROOT / ("atlus_old_dataset_" + uuid.uuid4().hex)
        for directory in (DATA, staging, backup):
            check_workspace_directory(directory)
        DATA.rename(backup)
        try:
            staging.rename(DATA)
        except BaseException:
            backup.rename(DATA)
            raise
        try:
            remove_workspace_tree(backup)
        except PermissionError as exc:
            raise RuntimeError(f"The new dataset is installed, but Windows blocked removal of {backup}. "
                               "Close programs locking that directory before removing the old backup.") from exc
        print(f"Finished: {len(table)} city graphs + dataset/traffic_index.csv")
        print("Labels excluded because no original graph exists:", sorted(set(labels.City) - used))
        print("Crop: a 20 km by 20 km city-centre box, limited by original graph coverage.")
    finally:
        if staging.exists():
            remove_workspace_tree(staging)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Prepare and verify in temporary storage; preserve dataset/.")
    main(check_only=parser.parse_args().check)
