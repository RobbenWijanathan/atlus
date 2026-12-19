"""Focused crosswalk and dose-selection checks for the DDL correction."""
import unittest

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from atlus.traffic_index_ddl_speed import coverage_crosswalk, select_strength


class DDLSpeedTests(unittest.TestCase):
    def test_same_country_and_polygon_are_insufficient_without_city_identity(self):
        cohort = pd.DataFrame({"city": ["Dubai", "Sharjah", "Delhi"]},
                              index=["dubai__united_arab_emirates", "sharjah__united_arab_emirates", "delhi__india"])
        geography = pd.DataFrame({
            "world_lon": [1., 1.1, 3.], "world_lat": [1., 1.1, 3.],
            "country_iso3": ["ARE", "ARE", "IND"],
            "min_lon": [.9, 1., 2.9], "max_lon": [1.1, 1.2, 3.1],
            "min_lat": [.9, 1., 2.9], "max_lat": [1.1, 1.2, 3.1],
        }, index=cohort.index)
        boundaries = gpd.GeoDataFrame({
            "id": ["ARE-dubai", "IND-delhi"], "alpha3": ["ARE", "IND"],
            "name": ["Dubai", "New Delhi"], "traffic_year": [2019, 2019],
            "uncongested_speed_index": [.1, .2], "congestion_index": [.3, -.1],
        }, geometry=[box(.5,.5,1.5,1.5), box(2.5,2.5,3.5,3.5)], crs=4326)
        result = coverage_crosswalk(cohort, geography, boundaries)
        self.assertEqual(result.status.tolist(), ["matched", "different_agglomeration_name", "matched"])
        self.assertEqual(result.loc["sharjah__united_arab_emirates", "candidate_ids"], "ARE-dubai")
        self.assertTrue(pd.isna(result.loc["sharjah__united_arab_emirates", "ddl_id"]))

    def test_no_loss_selection_can_keep_a_partial_dose(self):
        target = pd.Series([100., 150., 270.])
        country = pd.Series(["A", "B", "C"])
        baseline = pd.Series([100., 100., 250.])
        adjustment = pd.Series([20., 0., 40.])
        choice, scores = select_strength(target, country, baseline, adjustment)
        self.assertEqual(choice, .5)
        self.assertFalse(scores.loc[1., "eligible"])
        self.assertEqual(scores.loc[.5, "high_mae"], 0)

    def test_no_loss_selection_can_keep_baseline(self):
        choice, _ = select_strength(pd.Series([100., 270.]), pd.Series(["A", "B"]),
                                    pd.Series([100., 250.]), pd.Series([40., 10.]))
        self.assertEqual(choice, 0.)


if __name__ == "__main__":
    unittest.main()
