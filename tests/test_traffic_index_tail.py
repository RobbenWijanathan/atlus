"""Check the fixed-split tail adjustment and its inner validation guard."""
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from atlus.traffic_index_tail import choose_multiplier, leaf_predictions


class TrafficIndexTailTests(unittest.TestCase):
    def test_reweighting_changes_only_leaves_with_mixed_labels(self):
        x = np.array([[0.], [0.], [1.], [1.]])
        y = np.array([100., 120., 180., 260.])
        fit = ExtraTreesRegressor(n_estimators=3, min_samples_leaf=2, random_state=42).fit(x, y)
        values, diagnostics = leaf_predictions(fit, (x, np.array([[0.], [1.]])), y, np.ones(4))
        np.testing.assert_allclose(values[1.0], [110, 220])
        np.testing.assert_allclose(values[2.0], [110, (180 + 2 * 260) / 3])
        np.testing.assert_allclose(diagnostics.mean_high_label_weight_share, [0, .5])

    def test_selection_rejects_better_tail_with_worse_overall_error(self):
        target = pd.Series([100., 100., 270., 270.])
        country = pd.Series(["A", "A", "A", "B"])
        predictions = pd.DataFrame({
            1.0: [100., 130., 200., 220.],
            1.5: [100., 130., 215., 225.],
            2.0: [160., 170., 245., 260.],
        })
        choice, scores = choose_multiplier(predictions, target, country)
        self.assertEqual(choice, 1.5)
        self.assertFalse(scores.loc[2.0, "eligible"])


if __name__ == "__main__":
    unittest.main()
