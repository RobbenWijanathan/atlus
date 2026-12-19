"""Tests for the matched uniform and population-weighted route panels."""
import unittest

import networkx as nx
import numpy as np
from pyproj import Transformer

from atlus.traffic_index_routes import route_length_matrix, route_summaries, tile_ids


class PopulationRouteTests(unittest.TestCase):
    def test_city_crossing_a_tile_edge_uses_both_tiles(self):
        self.assertEqual(tile_ids((9.9, 50, 10.1, 50.2)), ["R4_C19", "R4_C20"])

    def test_routes_keep_one_way_edges_and_unsnapped_pairs(self):
        graph = nx.MultiDiGraph()
        graph.add_node("a", x=0, y=0)
        graph.add_node("b", x=1000, y=0)
        graph.add_edge("a", "b", length=1500)
        graph.add_edge("a", "b", length=1200)
        xy = np.array([[0., 0.], [1000., 0.], [4000., 0.]])
        lengths, snapped = route_length_matrix(graph, Transformer.from_crs(3857, 3857), xy)
        np.testing.assert_array_equal(snapped, [True, True, False])
        self.assertEqual(lengths[0, 1], 1200)
        self.assertTrue(np.isinf(lengths[1, 0]))
        self.assertTrue(np.isinf(lengths[2]).all())

    def test_population_changes_pair_weights_on_the_same_support(self):
        xy = np.array([[0., 0.], [1000., 0.], [2000., 0.]])
        lengths = np.array([[0., 1000., np.inf], [1000., 0., np.inf], [np.inf, np.inf, 0.]])
        equal = route_summaries(xy, np.ones(3), lengths)
        weighted = route_summaries(xy, np.array([100., 100., 1.]), lengths)
        for name, value in equal["uniform"].items():
            self.assertAlmostEqual(value, equal["population"][name])
        self.assertEqual(equal["uniform"], weighted["uniform"])
        self.assertLess(weighted["population"]["unreachable_share"], equal["uniform"]["unreachable_share"])


if __name__ == "__main__":
    unittest.main()
