"""Checks for independent mode-share joining in the Numbeo experiment."""
import unittest

import pandas as pd

from atlus.traffic_index_mode_share import audited_crosswalk


class ModeShareCrosswalkTests(unittest.TestCase):
    def test_uses_latest_independent_row_in_the_right_country_and_geography(self):
        cohort = pd.DataFrame({"city": ["Montréal"], "country": ["Canada"]}, index=["montreal"])
        coords = pd.DataFrame({"world_lat": [45.5], "world_lon": [-73.57]}, index=cohort.index)
        row = dict(City="Montreal", Country="Canada", latitude=45.5, longitude=-73.57,
                   DataSource="Census", DataLink="https://example.org", Car=.6, Bus=.3,
                   Active=.1, year=2019, CityID="M1", ObsID="correct")
        observations = pd.DataFrame([
            row,
            {**row, "year": 2023, "ObsID": "leak", "DataSource": "Numbeo"},
            {**row, "year": 2024, "ObsID": "wrong_country", "Country": "United States"},
            {**row, "year": 2022, "ObsID": "far_away", "longitude": -120},
            {**row, "year": 2021, "ObsID": "missing_link", "DataLink": None},
            {**row, "year": 2020, "ObsID": "invalid_shares", "Bus": .7},
        ])
        match = audited_crosswalk(cohort, coords, observations).loc["montreal"]
        self.assertEqual(match.status, "matched")
        self.assertEqual(match.source_obs_id, "correct")
        self.assertEqual(match.eligible_observations, 1)

    def test_does_not_choose_an_arbitrary_conflicting_latest_observation(self):
        cohort = pd.DataFrame({"city": ["Example"], "country": ["Canada"]}, index=["example"])
        coords = pd.DataFrame({"world_lat": [45.5], "world_lon": [-73.57]}, index=cohort.index)
        row = dict(City="Example", Country="Canada", latitude=45.5, longitude=-73.57,
                   DataSource="Census", DataLink="https://example.org", Car=.6, Bus=.3,
                   Active=.1, year=2019, CityID="M1", ObsID="A")
        observations = pd.DataFrame([row, {**row, "Car": .5, "Bus": .4, "ObsID": "B"}])
        self.assertEqual(audited_crosswalk(cohort, coords, observations).loc["example", "status"],
                         "conflicting_latest_observations")


if __name__ == "__main__":
    unittest.main()
