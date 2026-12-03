"""Data integrity tests on physical road representations, not model performance."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
from shapely.geometry import LineString

from atlus.data import file_hash
from atlus.graph_cleaning import clean_graph, crop_main_roads, numeric_tag, parse_boolean, prepare_graph_file, tag_values


def tiny_graph():
    graph = nx.MultiDiGraph(crs="EPSG:4326", simplified="True")
    for node, x, y in [("a", 106, -6), ("b", 106.001, -6), ("c", 106.001, -6.001), ("d", 106.01, -6.01)]:
        graph.add_node(node, x=str(x), y=str(y), street_count="9")
    line = LineString([(106, -6), (106.0005, -5.9999), (106.001, -6)])
    graph.add_edge("a", "b", osmid="[11, 12]", highway="['primary', 'secondary']", geometry=line.wkt,
                   length="114", oneway="False", lanes="['2', '3']", maxspeed="30 mph")
    graph.add_edge("b", "a", osmid="[12, 11]", highway="primary", geometry=LineString(list(line.coords)[::-1]).wkt,
                   length="114", oneway="False", lanes="", maxspeed="signals")
    # Same endpoints but a distinct physical parallel road.
    graph.add_edge("a", "b", osmid="13", highway="primary", length="120", oneway="True",
                   geometry=LineString([(106, -6), (106.0005, -6.0002), (106.001, -6)]).wkt)
    graph.add_edge("b", "c", osmid="14", highway="residential", length="110", oneway="yes")
    return graph


class DatasetChecks(unittest.TestCase):
    def test_reusable_crop_retains_main_roads_parallel_edges_and_source(self):
        graph = tiny_graph()
        # OSMnx expects numeric coordinates when operating on a loaded graph.
        for _, attrs in graph.nodes(data=True):
            attrs["x"], attrs["y"] = float(attrs["x"]), float(attrs["y"])
        cropped = crop_main_roads(graph, 106, -6)
        self.assertEqual(cropped.number_of_edges(), 3)
        self.assertEqual(cropped.number_of_edges("a", "b"), 2)
        self.assertEqual(graph.number_of_edges(), 4)

    def test_reciprocal_pairs_parallel_roads_components_and_missing_tags(self):
        graph = tiny_graph()
        cleaned, physical, audit, _, _ = clean_graph(graph)
        self.assertEqual(cleaned.number_of_edges(), 4)
        self.assertEqual(physical.number_of_edges(), 3)
        self.assertEqual(physical.number_of_edges("a", "b"), 2)
        self.assertEqual(audit["reciprocal_pairs"], 1)
        self.assertEqual(audit["weak_components"], 2)
        self.assertEqual(audit["isolated_nodes"], 1)
        self.assertEqual(cleaned.nodes["a"]["physical_street_degree"], 2)
        self.assertEqual(cleaned.nodes["a"]["street_count_raw"], "9")
        self.assertEqual(cleaned["b"]["a"][0]["lanes_values"], "[]")
        self.assertEqual(cleaned["b"]["a"][0]["maxspeed_kmh_values"], "[]")
        self.assertFalse(audit["major_only"])
        self.assertGreater(audit["hull_area_km2"], 0)

    def test_same_direction_duplicates_not_erased_and_loops_retained(self):
        graph = tiny_graph()
        graph.add_edge("a", "b", **dict(graph["a"]["b"][0]))
        graph.add_edge("c", "c", length="10", osmid="15", geometry=LineString([(106.001, -6.001), (106.0011, -6.0011), (106.001, -6.001)]).wkt)
        cleaned, physical, audit, _, _ = clean_graph(graph)
        self.assertEqual(cleaned.number_of_edges(), 6)
        self.assertEqual(physical.number_of_edges(), 5)
        self.assertEqual(audit["self_loops"], 1)

    def test_safe_parsing_and_units(self):
        self.assertEqual(tag_values("['primary', 'secondary']"), ["primary", "secondary"])
        self.assertEqual(tag_values("none"), [])
        with self.assertRaises(ValueError):
            tag_values("[__import__('os').system('invalid')]")
        self.assertEqual(numeric_tag("30 mph", speed=True), ([48.28032], []))
        self.assertEqual(numeric_tag("2;3"), ([2., 3.], []))
        self.assertEqual(numeric_tag("signals", speed=True), ([], []))
        self.assertEqual(numeric_tag("RO:urban", speed=True), ([], ["RO:urban"]))
        self.assertIsNone(parse_boolean("unknown"))
        self.assertFalse(parse_boolean("False"))

    def test_invalid_coordinates_rejected_and_observed_geometry_derives_length(self):
        graph = tiny_graph()
        graph["a"]["b"][0]["length"] = "missing"
        cleaned, _, audit, _, _ = clean_graph(graph)
        self.assertGreater(cleaned["a"]["b"][0]["length"], 0)
        self.assertEqual(audit["counts"]["length_derived"], 1)
        graph.nodes["a"]["x"] = "nan"
        with self.assertRaisesRegex(ValueError, "coordinate"):
            clean_graph(graph)

    def test_source_untouched_roundtrip_and_stale_artifacts_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, out = root / "raw.graphml", root / "clean"
            nx.write_graphml(tiny_graph(), source)
            before = file_hash(source)
            audit = prepare_graph_file(source, out)
            self.assertEqual(before, file_hash(source))
            self.assertEqual(audit, prepare_graph_file(source, out))
            directed = nx.read_graphml(out / "directed.graphml", force_multigraph=True)
            self.assertEqual(directed.number_of_edges(), 4)
            with (out / "physical.graphml").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Modified"):
                prepare_graph_file(source, out)


if __name__ == "__main__":
    unittest.main()
