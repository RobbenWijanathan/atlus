"""Focused checks for the country-transfer runner's scoring boundaries."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from atlus.traffic_index_accuracy import (
    COMPONENTS,
    PANELS,
    country_folds,
    country_weights,
    extract_city,
    preprocess,
    validate_folds,
    weighted_quantile,
)


class TrafficIndexAccuracyTests(unittest.TestCase):
    def test_country_folds_are_deterministic_and_reject_cross_country_metros(self):
        cohort = pd.DataFrame(
            {"country": ["C", "A", "B", "A", "D", "C"], "split_group": list("abcdef")},
            index=list("uvwxyz"),
        )
        folds = country_folds(cohort.country, 4)
        validate_folds(cohort, folds, 4, country_disjoint=True)
        shuffled = country_folds(cohort.country.iloc[::-1], 4)
        pd.testing.assert_series_equal(folds, shuffled.reindex(folds.index))
        cohort.loc[["u", "v"], "split_group"] = "shared"
        with self.assertRaisesRegex(ValueError, "split_group crosses"):
            validate_folds(cohort, folds, 4, country_disjoint=True)

    def test_weights_and_median_give_countries_equal_influence(self):
        weights = country_weights(pd.Series(["A", "A", "A", "B"]))
        self.assertAlmostEqual(weights[:3].sum(), weights[3])
        np.testing.assert_allclose(weights.mean(), 1)
        self.assertEqual(weighted_quantile(np.array([1, 2, 3, 10]), weights, .5), 3)

    def test_windows_checkout_restores_only_exact_recorded_bytes(self):
        canonical = b"<graphml>\n</graphml>\n"
        graph_hash = sha256(canonical).hexdigest()
        with TemporaryDirectory() as temp:
            source = Path(temp) / "city.graphml"
            cache = Path(temp) / "features"
            checked_out = canonical.replace(b"\n", b"\r\n")
            source.write_bytes(checked_out)

            def inspect_staged(path, *args, **kwargs):
                self.assertEqual(path.read_bytes(), canonical)
                return {"node_count": 1}, {}

            with patch("atlus.traffic_index_accuracy.cached_features", side_effect=inspect_staged) as extract:
                self.assertEqual(extract_city((source, cache, "city", graph_hash)),
                                 ("city", {"node_count": 1}, True))
                self.assertEqual(source.read_bytes(), checked_out)
                source.write_bytes(checked_out + b"changed")
                with self.assertRaisesRegex(ValueError, "Changed graph"):
                    extract_city((source, cache, "city", graph_hash))
                extract.assert_called_once()

    def test_holdout_values_do_not_affect_preprocessing(self):
        panel = pd.DataFrame({"x": [1, 3, 1000, np.nan], "z": [2, np.nan, 1000, np.nan]})
        train, test = panel.index[:2], panel.index[2:]
        transformed_train, transformed_test = preprocess(panel, train, test)
        np.testing.assert_allclose(transformed_train, [[-1, 0], [1, 0]])
        np.testing.assert_allclose(transformed_test, [[998, 998], [0, 0]])
        forbidden = {"city_id", "country", "traffic_index", *COMPONENTS}
        for columns in PANELS.values():
            self.assertFalse(forbidden.intersection(columns))


if __name__ == "__main__":
    unittest.main()
