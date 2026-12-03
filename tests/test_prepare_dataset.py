"""Regression checks for the simple graph dataset; no network or training."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import stat
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx
import osmnx as ox
import pandas as pd
from pyproj import Geod

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_dataset as prep


def anchorage_graph():
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    for node, lon, lat in [
        (1, -149.9003, 61.2181), (2, -149.89, 61.215),
        (3, -148.81, 60.80), (4, -148.80, 60.79),
        (5, -149.895, 61.217),
    ]:
        graph.add_node(node, x=lon, y=lat)
    graph.add_edge(1, 2, highway="primary", length=650.0)
    graph.add_edge(1, 2, highway="secondary", length=660.0)
    graph.add_edge(2, 1, highway="primary", length=650.0)
    graph.add_edge(1, 5, highway="residential", length=300.0)
    graph.add_edge(3, 4, highway="primary", length=1200.0)
    return graph


def places():
    return pd.DataFrame([{
        "city": "Anchorage", "city_ascii": "Anchorage", "country": "United States",
        "city_key": "anchorage", "ascii_key": "anchorage", "country_key": "united_states",
        "lat": 61.1508, "lng": -149.1091,
    }])


class SimpleDatasetChecks(unittest.TestCase):
    def test_cleanup_handles_readonly_directories_and_rejects_other_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            temporary = root / "atlus_old_dataset_test"
            child = temporary / "readonly"
            child.mkdir(parents=True)
            (child / "data.txt").write_text("old data", encoding="utf-8")
            child.chmod(stat.S_IREAD | stat.S_IEXEC)
            with patch.object(prep, "ROOT", root):
                prep.remove_workspace_tree(temporary)
                with self.assertRaisesRegex(RuntimeError, "non-temporary"):
                    prep.remove_workspace_tree(root / "dataset")
                with self.assertRaisesRegex(RuntimeError, "outside this repository"):
                    prep.remove_workspace_tree(root.parent / "atlus_old_dataset_outside")
            self.assertFalse(temporary.exists())

    def test_wrong_municipality_point_is_empty_and_reviewed_centre_retains_roads(self):
        graph = anchorage_graph()
        geod = Geod(ellps="WGS84")
        with self.assertRaises(ValueError):
            prep.crop_main_roads(graph, -149.1091, 61.1508, geod)
        cropped = prep.crop_main_roads(graph, -149.9003, 61.2181, geod)
        self.assertEqual(set(cropped), {1, 2})
        self.assertEqual(cropped.number_of_edges(), 3)
        self.assertEqual(cropped.number_of_edges(1, 2), 2)
        self.assertTrue(cropped.has_edge(2, 1))
        self.assertEqual(graph.number_of_edges(), 5)

    def test_anchorage_override_roundtrip_and_label_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "anchorage" / "anchorage_roads.graphml"
            source.parent.mkdir()
            destination = root / "roads"
            destination.mkdir()
            ox.save_graphml(anchorage_graph(), source)
            original = source.read_bytes()
            labels = pd.DataFrame({"City": ["Anchorage, AK, United States"], "Traffic Index": [123.4]})
            record = prep.prepare_graph(source, labels, places(), destination, Geod(ellps="WGS84"))
            restored = ox.load_graphml(root / record["graph_file"])
            self.assertEqual(record["City"], restored.graph["city"])
            self.assertEqual(record["Traffic Index"], 123.4)
            self.assertAlmostEqual(float(restored.graph["crop_centre_lon"]), -149.9003)
            self.assertIn("reviewed", restored.graph["crop_centre_source"])
            self.assertEqual(restored.number_of_edges(), 3)
            self.assertNotIn("Traffic Index", restored.graph)
            self.assertEqual(original, source.read_bytes())

    def test_ambiguous_city_is_rejected_without_selecting_first_label(self):
        labels = pd.DataFrame({
            "City": ["Springfield, IL, United States", "Springfield, MA, United States"],
            "Traffic Index": [100.0, 200.0],
        })
        with self.assertRaisesRegex(ValueError, "matching needs review"):
            prep.prepare_graph(Path("springfield/springfield_roads.graphml"), labels,
                               places(), Path("unused"), Geod(ellps="WGS84"))

    def test_failed_build_preserves_original_dataset_and_cleans_temporary_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "dataset"
            source = data / "city_visuals" / "osm_city_data" / "anchorage" / "anchorage_roads.graphml"
            source.parent.mkdir(parents=True)
            graph = anchorage_graph()
            for _, _, attrs in graph.edges(data=True):
                attrs["highway"] = "residential"
            ox.save_graphml(graph, source)
            original = source.read_bytes()
            (data / "city_quality").mkdir()
            pd.DataFrame({"City": ["Anchorage, AK, United States"], "Traffic Index": [123.4]}).to_csv(
                data / "city_quality" / "city_traffic.csv", index=False)
            (data / "city_master").mkdir()
            places().to_csv(data / "city_master" / "worldcities.csv", index=False)
            marker = data / "original.txt"
            marker.write_text("preserve on failure", encoding="utf-8")
            with patch.object(prep, "ROOT", root), patch.object(prep, "DATA", data):
                with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "datasets preserved"):
                    prep.main()
            self.assertEqual(source.read_bytes(), original)
            self.assertTrue(marker.is_file())
            self.assertFalse((data / "roads").exists())
            self.assertEqual(list(root.glob("atlus_dataset_*")), [])

    def test_check_preserves_sources_and_successful_install_contains_only_graphs_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "dataset"
            source = data / "city_visuals" / "osm_city_data" / "anchorage" / "anchorage_roads.graphml"
            source.parent.mkdir(parents=True)
            ox.save_graphml(anchorage_graph(), source)
            (data / "city_quality").mkdir()
            pd.DataFrame({"City": ["Anchorage, AK, United States"], "Traffic Index": [123.4]}).to_csv(
                data / "city_quality" / "city_traffic.csv", index=False)
            (data / "city_master").mkdir()
            places().to_csv(data / "city_master" / "worldcities.csv", index=False)
            marker = data / "unrelated.txt"
            marker.write_text("remove after a successful build", encoding="utf-8")
            with patch.object(prep, "ROOT", root), patch.object(prep, "DATA", data), redirect_stdout(StringIO()):
                prep.main(check_only=True)
                self.assertTrue(source.is_file())
                self.assertTrue(marker.is_file())
                prep.main()
            self.assertEqual({item.name for item in data.iterdir()}, {"roads", "traffic_index.csv"})
            labels = pd.read_csv(data / "traffic_index.csv")
            self.assertEqual(labels["City"].tolist(), ["Anchorage, AK, United States"])
            self.assertEqual(labels["Traffic Index"].tolist(), [123.4])
            graph = ox.load_graphml(data / labels.iloc[0].graph_file)
            self.assertEqual(graph.number_of_edges(), 3)
            self.assertEqual(list(root.glob("atlus_old_dataset_*")), [])
            self.assertEqual(list(root.glob("atlus_dataset_*")), [])


if __name__ == "__main__":
    unittest.main()
