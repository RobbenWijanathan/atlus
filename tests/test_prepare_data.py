"""Small synthetic fixtures for matching, leakage prevention, and artifact integrity."""

import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from atlus.data import file_hash
from atlus.prepare_data import (
    CONTEXT_FEATURES, GHS, clean_ghsl, clean_world, combine_groups,
    context_feature_matrix, load_prepared_dataset, match_world, missing_mask,
    numeric, prepare, split_conflicts,
)


def ghsl_rows():
    return pd.DataFrame([dict(zip(GHS, ["1", "Alpha", "Alpha", "Testland", "Testland", "300", "6,000,000.5", "High"]))])


def world_rows():
    return pd.DataFrame([dict(id="10", city="Alpha", city_ascii="Alpha", country="Testland",
        iso2="NA", iso3="TST", admin_name="North", lat="-6", lng="106", population="", capital="")])


def fixture(root):
    data, configs = root / "dataset", root / "configs"
    (data / "roads").mkdir(parents=True)
    configs.mkdir()
    ghsl_rows().to_csv(data / "ghs_urban.csv", index=False)
    world_rows().to_csv(data / "worldcities.csv", index=False)
    pd.DataFrame([{"City": "Alpha, Testland", "Rank": "1", "Quality of Life Index": "0",
        "Traffic Commute Time Index": "35", "Purchasing Power Index": "80", "Cost of Living Index": "40",
        "Property Price to Income Ratio": "6"}]).to_csv(data / "city_quality_of_life.csv", index=False)
    graph = nx.MultiDiGraph(crs="EPSG:4326", city="Alpha, Testland")
    graph.add_node(1, x=106.0, y=-6.0)
    graph.add_node(2, x=106.001, y=-6.001)
    graph.add_edge(1, 2, highway="primary", length=150)
    nx.write_graphml(graph, data / "roads/alpha__testland.graphml")
    pd.DataFrame([{"City": "Alpha, Testland", "Traffic Index": 123.4,
                   "graph_file": "roads/alpha__testland.graphml"}]).to_csv(data / "traffic_index.csv", index=False)
    pd.DataFrame([dict(city_id="alpha__testland", ghsl_urban_centre_id="1", verification_lon=106,
        verification_lat=-6, ghsl_source_sha256=file_hash(data / "ghs_urban.csv"),
        geometry_source_sha256="a" * 64, evidence="Reviewed synthetic geographic fixture")]).to_csv(configs / "metadata_matches.csv", index=False)
    pd.DataFrame(columns=["city_id", "split_group"]).to_csv(configs / "metro_groups.csv", index=False)
    return data, configs


class MetadataChecks(unittest.TestCase):
    def test_numeric_markers_units_and_iso_na(self):
        parsed = numeric(pd.Series(["1,200", "-", "N/A", "inf", "-3", "1,23"]), positive=True)
        self.assertEqual(parsed.iloc[0], 1200)
        self.assertTrue(parsed.iloc[1:].isna().all())
        self.assertFalse(missing_mask(pd.Series(["NA"]), "iso2").iloc[0])
        clean = clean_world(world_rows(), [])
        self.assertEqual(clean.country_iso2.tolist(), ["NA"])
        self.assertNotIn("population", clean)
        ghsl = clean_ghsl(ghsl_rows(), [])
        self.assertAlmostEqual(ghsl.iloc[0].population_density_people_per_km2, 6_000_000.5 / 300)
        self.assertEqual(ghsl.iloc[0].population, 6_000_000.5)

    def test_conflicting_ghsl_ids_are_quarantined_without_join_expansion(self):
        raw = pd.concat([ghsl_rows(), ghsl_rows()], ignore_index=True)
        raw.loc[1, "Urban centre population (people) - 2025"] = "9000000"
        issues = []
        clean = clean_ghsl(raw, issues)
        self.assertEqual(len(clean), 0)
        self.assertEqual(len(issues), 2)
        raw.loc[1, "Urban centre ID"] = "2"
        raw.loc[1, "Urban centre area (km2) - 2025"] = "-"
        clean = clean_ghsl(raw, [])
        self.assertFalse(clean.loc[clean.ghsl_urban_centre_id.eq(2), "numeric_valid"].item())

    def test_world_candidates_need_country_region_and_unambiguous_evidence(self):
        raw = pd.concat([world_rows(), world_rows()], ignore_index=True)
        raw.loc[1, "id"] = "11"
        world = clean_world(raw, [])
        city = dict(city_id="alpha__testland", city="Alpha", region="", country="Testland",
                    min_lon=105, max_lon=107, min_lat=-7, max_lat=-5)
        selected, status, _ = match_world(city, world)
        self.assertIsNone(selected)
        self.assertEqual(status, "ambiguous")
        world.loc[1, "country_key"] = "otherland"
        selected, status, _ = match_world(city, world)
        self.assertEqual(selected.worldcity_id, 10)
        self.assertEqual(status, "matched")

    def test_allowlist_and_city_order_prevent_target_leakage(self):
        manifest = pd.DataFrame(dict(city_id=["b", "a"], context_eligible=[True, True],
            population=[200, 100], population_density_people_per_km2=[20, 10],
            traffic_index=[300, 400], Rank=[1, 2], worldcity_id=[5, 6]))
        features = context_feature_matrix(manifest)
        self.assertEqual(features.index.tolist(), ["b", "a"])
        self.assertEqual(tuple(features.columns), CONTEXT_FEATURES)
        for unsafe in ["traffic_index", "Rank", "worldcity_id", "Traffic Commute Time Index"]:
            with self.assertRaisesRegex(ValueError, "allowed"):
                context_feature_matrix(manifest, [unsafe])
        manifest.loc[0, "context_eligible"] = False
        with self.assertRaisesRegex(ValueError, "complete-case"):
            context_feature_matrix(manifest)

    def test_groups_are_transitive_and_saved_split_conflicts_are_reported(self):
        manifest = pd.DataFrame(dict(city_id=["a", "b", "c"], ghsl_urban_centre_id=[1, 2, 2]))
        metros = pd.DataFrame(dict(city_id=["a", "b"], split_group=["metro", "metro"]))
        grouped = combine_groups(manifest, metros)
        self.assertEqual(grouped.split_group.nunique(), 1)
        splits = pd.DataFrame(dict(city_id=["a", "b", "c"], partition=["development", "development", "test"], fold=[0, 0, -1]))
        self.assertEqual(len(split_conflicts(grouped, splits)), 3)
        self.assertEqual(splits.partition.tolist(), ["development", "development", "test"])

    def test_prepared_roundtrip_alignment_fingerprints_and_raw_preservation(self):
        with tempfile.TemporaryDirectory() as directory:
            data, configs = fixture(Path(directory))
            original = {name: file_hash(data / name) for name in ["ghs_urban.csv", "worldcities.csv", "city_quality_of_life.csv", "traffic_index.csv"]}
            manifest = prepare(data, configs)
            self.assertEqual(manifest.city_id.tolist(), ["alpha__testland"])
            self.assertEqual(manifest.traffic_index.tolist(), [123.4])
            self.assertEqual(context_feature_matrix(manifest).shape, (1, 2))
            exported = pd.read_csv(data / "processed/worldcities.csv", keep_default_na=False)
            self.assertEqual(exported.country_iso2.tolist(), ["NA"])
            self.assertNotIn("population", exported)
            self.assertNotIn("name_key", exported)
            for name, digest in original.items():
                path = data / name if name == "traffic_index.csv" else data / "raw" / name
                self.assertEqual(file_hash(path), digest)
            pd.testing.assert_frame_equal(manifest, load_prepared_dataset(data, configs))
            # A Git checkout changing CRLF to LF is not a semantic config change.
            config = configs / "metadata_matches.csv"
            config.write_bytes(config.read_bytes().replace(b"\r\n", b"\n"))
            pd.testing.assert_frame_equal(manifest, load_prepared_dataset(data, configs))
            self.assertEqual(len(prepare(data, configs)), 1)
            path = data / "processed/context_features.csv"
            path.write_text(path.read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact"):
                load_prepared_dataset(data, configs)
            prepare(data, configs, rebuild=True)
            source = data / "raw/worldcities.csv"
            source.write_text(source.read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed input"):
                load_prepared_dataset(data, configs)

    def test_stale_reviewed_ghsl_source_does_not_become_a_name_only_match(self):
        with tempfile.TemporaryDirectory() as directory:
            data, configs = fixture(Path(directory))
            ghsl = pd.read_csv(data / "ghs_urban.csv", keep_default_na=False)
            ghsl.loc[0, "Urban centre population (people) - 2025"] = "7000000"
            ghsl.to_csv(data / "ghs_urban.csv", index=False)
            manifest = prepare(data, configs)
            self.assertEqual(len(manifest), 1)  # Graph-only city is retained.
            self.assertFalse(manifest.context_eligible.item())
            self.assertTrue(np.isnan(manifest.population.item()))
            self.assertIn("different GHSL source", manifest.context_exclusion.item())

    def test_config_changes_are_rejected_on_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            data, configs = fixture(Path(directory))
            prepare(data, configs)
            path = configs / "metro_groups.csv"
            path.write_text(path.read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_prepared_dataset(data, configs)


if __name__ == "__main__":
    unittest.main()
