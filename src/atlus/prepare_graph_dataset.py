"""Build a versioned graph-only dataset and a reproducible full-drive download queue.

No training and no target fabrication. Raw files/previous benchmarks are read-only.
Run: python -m atlus.prepare_graph_dataset --dataset-root dataset
"""

import argparse
import importlib.metadata
import json
import shutil
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
from pyproj import Transformer
from shapely.geometry import mapping
from shapely.ops import transform

from .city_context import context_paths, load_context_tables, load_geometries, match_context
from .data import choose_label, city_identity, file_hash, graph_bounds, normalize_name, write_json
from .graph_cleaning import CLEANING_VERSION, prepare_graph_file


def version_info():
    return {p: importlib.metadata.version(p) for p in ["networkx", "osmnx", "numpy", "pandas", "shapely", "pyproj"]}


def load_registry(root, configs):
    """Graph matching does NOT depend on PNG validity or GHSL completeness."""
    root, configs = Path(root), Path(configs)
    labels = pd.read_csv(root / "city_quality/city_traffic.csv", usecols=["City", "Traffic Index"], dtype=str).fillna("")
    if labels.City.duplicated().any():
        raise ValueError("Duplicate full target city labels; resolve them before dataset preparation")
    overrides_table = pd.read_csv(configs / "city_overrides.csv").fillna("")
    if overrides_table.folder.duplicated().any():
        raise ValueError("Duplicate graph city overrides")
    overrides = overrides_table.set_index("folder").to_dict("index")
    groups = pd.read_csv(configs / "metro_groups.csv").set_index("city_id").split_group.to_dict()
    records, matched, issues = [], {}, []
    for folder in sorted((root / "city_visuals/osm_city_data").iterdir()):
        if not folder.is_dir():
            continue
        graph = folder / (folder.name + "_roads.graphml")
        if not graph.exists():
            issues.append(dict(source=folder.name, reason="Missing expected GraphML"))
            continue
        candidates = [name for name in labels.City if normalize_name(name.split(",")[0]) == normalize_name(folder.name)]
        try:
            name = choose_label(folder.name, candidates, overrides)
            bbox = graph_bounds(graph)
            if folder.name in overrides:
                check = overrides[folder.name]
                x, y = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
                if not (float(check["min_lon"]) <= x <= float(check["max_lon"]) and float(check["min_lat"]) <= y <= float(check["max_lat"])):
                    raise ValueError("Graph location fails reviewed homonym override")
            if name in matched:
                raise ValueError("Multiple graphs match the same target city")
            matched[name] = (graph, bbox)
        except (ValueError, OSError) as exc:
            issues.append(dict(source=graph.relative_to(root).as_posix(), reason=str(exc)))
    for label in labels.to_dict("records"):
        city = label["City"]
        identifier = city_identity(city)
        parts = [x.strip() for x in city.split(",")]
        target = pd.to_numeric(label["Traffic Index"], errors="coerce")
        if pd.isna(target) or not float("-inf") < float(target) < float("inf"):
            raise ValueError(f"Invalid original target for {city}")
        entry = dict(city_id=identifier, city=parts[0], country=parts[-1], region=", ".join(parts[1:-1]),
            traffic_index=float(target), target_value_raw=label["Traffic Index"],
            target_provider="unverified_Numbeo_format", target_edition="unknown", target_reference_period="unknown",
            target_provenance_status="needs_source_edition_verification", split_group=groups.get(identifier, identifier),
            graph_status="missing", source_graph_path="", source_graph_sha256="")
        if city in matched:
            path, bbox = matched[city]
            entry.update(graph_status="available", source_graph_path=path.relative_to(root).as_posix(),
                source_graph_sha256=file_hash(path), graph_bounds=json.dumps(bbox),
                image_path=(path.parent / (path.parent.name + "_roads.png")).relative_to(root).as_posix())
        records.append(entry)
    registry = pd.DataFrame(records).sort_values("city_id").reset_index(drop=True)
    if registry.city_id.duplicated().any():
        raise ValueError("City identity collision")
    return registry, issues


def assert_inputs(build, expected):
    path = Path(build) / "build.json"
    if path.exists():
        if json.loads(path.read_text())["inputs"] != expected:
            raise ValueError("Source/data/configuration/packages changed. Start a new dataset build; previous files preserved.")
    else:
        def git(*args):
            return subprocess.check_output(["git", *args], text=True).strip()
        write_json(path, dict(inputs=expected, created_utc=datetime.now(timezone.utc).isoformat(),
            source_commit=git("rev-parse", "HEAD"), dirty_worktree=bool(git("status", "--porcelain")),
            purpose="Dataset preparation only; no evaluation partitions created or moved"))


def prepare_boundaries(root, registry, out, configs, policy):
    """Use existing qualified GHSL rules; polygons remain label-footprint proxies."""
    report = out / "boundary_review"
    report.mkdir(exist_ok=True)
    available = registry[registry.graph_status == "available"].copy()
    audit = {"matching": [dict(kind="folder", item=Path(row.source_graph_path).parent.name,
        status="included", graph_bounds=json.loads(row.graph_bounds)) for row in available.itertuples()]}
    table, paths = load_context_tables(root, report)
    _, matched = match_context(available, audit, table, paths, configs / "ghsl_overrides.csv", report)
    geometries, _, invalid = load_geometries(paths["geometry"])
    project = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True).transform
    boundary_rows = []
    for row in matched.itertuples():
        boundary = transform(project, geometries[str(row.ghsl_urban_centre_id)])
        if not boundary.is_valid or boundary.is_empty:
            continue
        target = out / "boundaries" / (row.city_id + ".geojson")
        target.parent.mkdir(exist_ok=True)
        properties = dict(city_id=row.city_id, ghsl_urban_centre_id=str(row.ghsl_urban_centre_id),
            ghsl_name=row.ghsl_name, reference_year=2025, source_sha256=file_hash(paths["geometry"]),
            match_evidence=row.match_evidence, method="GHSL_2025_urban_centre_polygon",
            label_boundary_compatibility="proxy_only_not_verified_exact", boundary_note=row.boundary_note)
        write_json(target, dict(type="Feature", properties=properties, geometry=mapping(boundary)))
        boundary_rows.append(dict(city_id=row.city_id, ghsl_urban_centre_id=str(row.ghsl_urban_centre_id),
            boundary_path=target.relative_to(out).as_posix(), boundary_sha256=file_hash(target),
            boundary_status="qualified_GHSL_proxy", boundary_area_km2=geometries[str(row.ghsl_urban_centre_id)].area / 1e6,
            ghsl_name=row.ghsl_name))
    boundaries = pd.DataFrame(boundary_rows)
    boundaries.to_csv(out / "boundary_manifest.csv", index=False)
    queue = registry.merge(boundaries, on="city_id", how="left", validate="one_to_one")
    queue["pilot"] = queue.city_id.isin(policy["pilot_city_ids"])
    queue["collection_status"] = queue.boundary_path.notna().map({True: "ready_for_download", False: "needs_boundary_review"})
    queue["collection_tier"] = "full_drive_GHSL_proxy"
    queue.to_csv(out / "collection_queue.csv", index=False)
    pilot = queue[queue.pilot].copy()
    pilot["pilot_order"] = pilot.city_id.map({city: i for i, city in enumerate(policy["pilot_city_ids"])})
    pilot.sort_values("pilot_order").to_csv(out / "pilot_queue.csv", index=False)
    return queue, boundaries


def group_report(registry, boundaries, out):
    """Candidate groups for later protocol review; NEVER create random splits here."""
    from .context_experiment import union_groups
    groups = union_groups(registry, boundaries) if len(boundaries) else {c: c for c in registry.city_id}
    table = registry[["city_id", "split_group"]].rename(columns={"split_group": "legacy_metro_group"})
    table["geographic_group"] = table.city_id.map(groups)
    table["evaluation_partition"] = "unassigned_preserve_actual_prior_run_before_training"
    table.to_csv(out / "geographic_groups.csv", index=False)
    table[table.geographic_group.duplicated(False)].to_csv(out / "shared_geographic_groups.csv", index=False)


def prepare_dataset(dataset_root, repo, output_root=None, resume=None):
    root, repo = Path(dataset_root).resolve(), Path(repo).resolve()
    policy_path = repo / "configs/graph_dataset_policy.json"
    policy = json.loads(policy_path.read_text())
    output_root = Path(output_root) if output_root else root / "city_graphs_v2"
    out = Path(resume) if resume else output_root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=True)
    print("Dataset build:", out, flush=True)
    if (out / "dataset_complete.json").exists():
        # Verify manifests BEFORE any write on resume.
        for name, digest in json.loads((out / "dataset_complete.json").read_text())["files"].items():
            if file_hash(out / name) != digest:
                raise ValueError(f"Modified dataset artifact: {name}")
    registry, matching_issues = load_registry(root, repo / "configs")
    inputs = dict(label_file=file_hash(root / "city_quality/city_traffic.csv"),
        graphs={row.city_id: row.source_graph_sha256 for row in registry.itertuples() if row.source_graph_sha256},
        source={p.name: file_hash(p) for p in (repo / "src/atlus").glob("*.py")},
        configs={p.name: file_hash(p) for p in (repo / "configs").iterdir() if p.is_file()},
        context={key: file_hash(path) for key, path in context_paths(root).items()}, packages=version_info())
    assert_inputs(out, inputs)
    registry.to_csv(out / "city_registry.csv", index=False)
    pd.DataFrame(matching_issues, columns=["source", "reason"]).to_csv(out / "graph_matching_issues.csv", index=False)
    registry[registry.graph_status == "missing"].to_csv(out / "missing_graphs.csv", index=False)
    shutil.copyfile(policy_path, out / "collection_policy.json")
    write_json(out / "label_provenance.json", dict(original_csv="city_quality/city_traffic.csv", sha256=inputs["label_file"],
        provider="unverified; columns resemble Numbeo", edition="unknown", reference_period="unknown",
        target="original numeric Traffic Index", policy="No new labels, pseudo-labels or cross-provider merges",
        next_action="Supply source export/URL and edition evidence before adding compatible labeled cities"))
    rows, failures = [], []
    for number, row in enumerate(registry[registry.graph_status == "available"].itertuples(), 1):
        graph_out = out / "cleaned_legacy" / row.city_id
        try:
            audit = prepare_graph_file(root / row.source_graph_path, graph_out)
            if file_hash(root / row.source_graph_path) != row.source_graph_sha256:
                raise ValueError("Raw GraphML changed during cleaning")
            rows.append(dict(city_id=row.city_id, city=row.city, country=row.country, region=row.region,
                traffic_index=row.traffic_index, source_graph_path=row.source_graph_path,
                source_graph_sha256=row.source_graph_sha256, collection_tier="legacy_major_roads",
                directed_graph_path=(graph_out / "directed.graphml").relative_to(out).as_posix(),
                directed_graph_sha256=file_hash(graph_out / "directed.graphml"),
                physical_graph_path=(graph_out / "physical.graphml").relative_to(out).as_posix(),
                physical_graph_sha256=file_hash(graph_out / "physical.graphml"),
                **{k: v for k, v in audit.items() if not isinstance(v, (list, dict))}))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            failures.append(dict(city_id=row.city_id, reason=str(exc)))
            write_json(graph_out / "failure.json", dict(error=str(exc), traceback=traceback.format_exc()))
        if number % 10 == 0 or number == 1:
            print(f"Cleaned/audited {number}/{(registry.graph_status == 'available').sum()}; failures={len(failures)}", flush=True)
        pd.DataFrame(rows).to_csv(out / "graph_manifest.csv", index=False)
    pd.DataFrame(failures, columns=["city_id", "reason"]).to_csv(out / "graph_exclusions.csv", index=False)
    queue, boundaries = prepare_boundaries(root, registry, out, repo / "configs", policy)
    group_report(registry, boundaries, out)
    manifest = pd.DataFrame(rows)
    summary = dict(dataset_version=policy["dataset_version"], labeled_cities=len(registry), source_graphs=int((registry.graph_status == "available").sum()),
        cleaned_legacy_graphs=len(rows), graph_failures=len(failures), missing_graphs=int((registry.graph_status == "missing").sum()),
        major_only_graphs=int(manifest.major_only.sum()) if len(rows) else 0,
        graph_review_flags=int((manifest.quality_status == "review").sum()) if len(rows) else 0,
        directed_edges=int(manifest.directed_edges.sum()) if len(rows) else 0,
        physical_streets=int(manifest.physical_streets.sum()) if len(rows) else 0,
        matched_boundary_proxies=len(boundaries), pilot_cities=int(queue.pilot.sum()),
        downloaded_full_drive_graphs=0, target_edition_verified=False,
        status="legacy_cleaned_and_collection_prepared; full-drive downloads and label provenance still required")
    write_json(out / "dataset_summary.json", summary)
    report_text = "# Atlus graph dataset preparation\n\n" + "\n".join(f"- {key}: {value}" for key, value in summary.items())
    report_text += "\n\nLegacy graphs remain major-road-only. No local streets were invented. See collection_queue.csv and pilot_queue.csv for the full-drive rebuild.\n"
    (out / "PREPARATION_REPORT.md").write_text(report_text, encoding="utf-8")
    names = [p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.suffix in {".csv", ".json", ".geojson", ".md"} and p.name != "dataset_complete.json" and "collection" not in p.parts]
    write_json(out / "dataset_complete.json", dict(files={name: file_hash(out / name) for name in names}))
    print(json.dumps(summary, indent=2), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    prepare_dataset(args.dataset_root, Path(__file__).resolve().parents[2], args.output_root, args.resume)


if __name__ == "__main__":
    main()
