"""Read-only dataset auditing, explicit city matching, and portable manifests."""

import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def normalize_name(value):
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def city_identity(label):
    parts = [part.strip() for part in label.split(",")]
    if len(parts) < 2 or any(not part for part in parts):
        raise ValueError(f"Expected city, optional region, country: {label!r}")
    return "__".join(normalize_name(part) for part in parts)


def choose_label(folder, candidates, overrides):
    """Never resolve homonymous cities by row order."""
    if folder in overrides:
        label = overrides[folder]["csv_city"]
        if label not in candidates:
            raise ValueError(f"Override for {folder} is not a candidate: {label}")
        return label
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous or unmatched folder {folder}: {candidates}; add an explicit override.")
    return candidates[0]


def graph_bounds(path):
    ns = "{http://graphml.graphdrawing.org/xmlns}"
    keys, xs, ys, crs = {}, [], [], None
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == ns + "key":
            keys[element.attrib["id"]] = element.attrib.get("attr.name")
        elif element.tag == ns + "data" and keys.get(element.attrib.get("key")) == "crs":
            crs = element.text
        elif element.tag == ns + "node":
            values = {keys.get(d.attrib["key"]): d.text for d in element.findall(ns + "data")}
            xs.append(float(values["x"]))
            ys.append(float(values["y"]))
            element.clear()
        elif element.tag == ns + "edge":
            element.clear()
    if not xs or not np.isfinite(xs + ys).all():
        raise ValueError("Graph has no finite node coordinates")
    if crs is None or not any(token in crs.lower() for token in ["4326", "wgs84", "wgs 84"]):
        raise ValueError(f"Expected geographic WGS84 graph coordinates, found {crs!r}")
    bounds = [min(xs), min(ys), max(xs), max(ys)]
    if not (-180 <= bounds[0] <= bounds[2] <= 180 and -90 <= bounds[1] <= bounds[3] <= 90):
        raise ValueError("Coordinates are outside longitude/latitude limits")
    return bounds


def build_manifest(dataset_root, config_dir, output_dir):
    """Audit every CSV row and map file; write all exclusions and overlap checks."""
    from PIL import Image
    from .preprocessing import prepare_image

    root, config_dir, out = map(Path, (dataset_root, config_dir, output_dir))
    out.mkdir(parents=True, exist_ok=True)
    csv_path = root / "city_quality/city_traffic.csv"
    maps = root / "city_visuals/osm_city_data"
    if not csv_path.is_file() or not maps.is_dir():
        raise FileNotFoundError(f"Expected city_quality/city_traffic.csv and city_visuals/osm_city_data under {root}")
    labels = pd.read_csv(csv_path, usecols=["City", "Traffic Index"])
    override_table = pd.read_csv(config_dir / "city_overrides.csv").fillna("")
    groups_table = pd.read_csv(config_dir / "metro_groups.csv").fillna("")
    if override_table.folder.duplicated().any() or groups_table.city_id.duplicated().any():
        raise ValueError("Duplicate keys in matching/group configurations")
    overrides = override_table.set_index("folder").to_dict("index")
    groups = groups_table.set_index("city_id").split_group.to_dict()
    report, records, used, seen_images = [], [], set(), {}
    expected_files = set()
    bounds_by_id, dimensions = {}, Counter()
    valid_labels = labels[labels.City.map(lambda x: isinstance(x, str) and bool(x.strip()))]
    duplicate_labels = set(valid_labels.loc[valid_labels.City.duplicated(False), "City"])
    folders = sorted(p for p in maps.iterdir() if p.is_dir())
    for folder in folders:
        image_path = folder / f"{folder.name}_roads.png"
        graph_path = folder / f"{folder.name}_roads.graphml"
        expected_files.update([image_path, graph_path])
        candidates = [label for label in valid_labels.City.unique()
                      if normalize_name(label.split(",")[0]) == normalize_name(folder.name)]
        label = None
        try:
            label = choose_label(folder.name, candidates, overrides)
            if label in duplicate_labels:
                raise ValueError("Duplicate full CSV city label; resolve source records explicitly")
            row = labels.loc[labels.City == label].iloc[0]
            target = float(row["Traffic Index"])
            if not np.isfinite(target):
                raise ValueError("Non-finite Traffic Index")
            if not image_path.is_file() or not graph_path.is_file():
                raise ValueError("Missing expected PNG or GraphML")
            with Image.open(image_path) as image:
                size = image.size
                image.verify()
            prepare_image(image_path)  # Full decode and blank-map check.
            dimensions[str(size)] += 1
            bounds = graph_bounds(graph_path)
            if folder.name in overrides:
                override = overrides[folder.name]
                center_x, center_y = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
                if not (float(override["min_lon"]) <= center_x <= float(override["max_lon"])
                        and float(override["min_lat"]) <= center_y <= float(override["max_lat"])):
                    raise ValueError(f"Graph bounds {bounds} disagree with location override")
            city_id = city_identity(label)
            if city_id in used:
                raise ValueError("Multiple image folders resolve to the same city ID")
            digest = file_hash(image_path)
            if digest in seen_images:
                raise ValueError(f"Duplicate image content of {seen_images[digest]}")
            seen_images[digest] = city_id
            used.add(city_id)
            parts = [part.strip() for part in label.split(",")]
            records.append(dict(city_id=city_id, city=parts[0], country=parts[-1],
                                region=", ".join(parts[1:-1]),
                                image_path=image_path.relative_to(root).as_posix(),
                                graph_path=graph_path.relative_to(root).as_posix(),
                                traffic_index=target, split_group=groups.get(city_id, city_id),
                                image_sha256=digest, graph_sha256=file_hash(graph_path)))
            bounds_by_id[city_id] = bounds
            report.append(dict(kind="folder", item=folder.name, status="included", reason="explicit override" if folder.name in overrides else "unique normalized city", csv_city=label, graph_bounds=bounds))
        except (ValueError, OSError, KeyError, ET.ParseError) as exc:
            report.append(dict(kind="folder", item=folder.name, status="excluded", reason=str(exc), csv_city=label))
    for path in sorted(maps.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".png", ".graphml"} and path not in expected_files:
            report.append(dict(kind="file", item=path.relative_to(root).as_posix(), status="excluded", reason="Unexpected path; expected <city>/<city>_roads.png/.graphml"))
    for index, row in labels.iterrows():
        try:
            city_id = city_identity(row.City)
            included = city_id in used
        except (ValueError, AttributeError):
            included = False
        reason = "matched to validated image"
        if not included:
            related = [entry for entry in report if entry["kind"] == "folder"
                       and normalize_name(entry["item"]) == normalize_name(str(row.City).split(",")[0])]
            reason = "; ".join(f"{entry['item']}: {entry['reason']} (resolved label: {entry.get('csv_city')})"
                               for entry in related) or "No corresponding image folder, or invalid city label"
            if related and all(entry["status"] == "included" for entry in related):
                reason = "Available map verified as a different homonymous city; no separate image. " + reason
        report.append(dict(kind="csv_row", item=int(index) + 2, csv_city=str(row.City),
                           status="included" if included else "excluded", reason=reason))
    manifest = pd.DataFrame(records)
    if len(manifest):
        manifest = manifest.sort_values("city_id").reset_index(drop=True)
    overlaps = []
    for i, a in enumerate(records):
        aa = bounds_by_id[a["city_id"]]
        for b in records[i + 1:]:
            bb = bounds_by_id[b["city_id"]]
            if max(aa[0], bb[0]) <= min(aa[2], bb[2]) and max(aa[1], bb[1]) <= min(aa[3], bb[3]):
                overlaps.append(dict(city_a=a["city_id"], city_b=b["city_id"], same_group=a["split_group"] == b["split_group"]))
    numeric_targets = pd.to_numeric(labels["Traffic Index"], errors="coerce")
    finite_targets = numeric_targets[np.isfinite(numeric_targets)]
    audit = dict(traffic_records=len(labels), png_files=len(list(maps.rglob("*.png"))),
                 graphml_files=len(list(maps.rglob("*.graphml"))), valid_cities=len(manifest),
                 image_dimensions=dict(dimensions),
                 traffic_range=[float(finite_targets.min()), float(finite_targets.max())] if len(finite_targets) else None,
                 duplicate_full_labels=sorted(duplicate_labels),
                 repeated_city_names=valid_labels.City.str.split(",").str[0].value_counts().loc[lambda s: s > 1].to_dict(),
                 unused_overrides=sorted(set(overrides) - {p.name for p in folders}),
                 unused_group_entries=sorted(set(groups) - used),
                 bounding_box_overlaps=overlaps, matching=report)
    old_manifest = out / "manifest.csv"
    if old_manifest.exists() and manifest_fingerprint(pd.read_csv(old_manifest).fillna("")) != manifest_fingerprint(manifest):
        raise ValueError("Dataset/manifest changed since this run. Use a new output directory; existing audit and manifest were preserved.")
    write_json(out / "data_audit.json", audit)
    pd.DataFrame(report).to_csv(out / "matching_report.csv", index=False)
    manifest.to_csv(out / "manifest.csv", index=False)
    if not len(manifest):
        raise ValueError(f"No valid cities; inspect {out / 'matching_report.csv'}")
    if any(not pair["same_group"] for pair in overlaps):
        raise ValueError("Overlapping graph bounds cross configured groups. Review data_audit.json and metro_groups.csv before splitting.")
    return manifest, audit


def manifest_fingerprint(manifest):
    return fingerprint(manifest.fillna("").sort_values("city_id").to_dict("records"))
