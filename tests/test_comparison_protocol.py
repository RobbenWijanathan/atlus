"""Full-cohort guards and provenance-based discovery for the three notebooks."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from atlus.data import write_json
from atlus.graph_experiment import DEFAULTS, enforce_shared_protocol, find_compatible_run, make_folds


def fixture(root):
    (root / "processed").mkdir()
    rows = pd.DataFrame([dict(city_id=f"city{i:03}__testland", city=f"City{i:03}", country="Testland",
        graph_path=f"roads/city{i:03}__testland.graphml", graph_sha256=f"graph{i}",
        traffic_index=50. + i, split_group=f"metro{i // 2:03}") for i in range(342)])
    rows.to_csv(root / "processed/city_manifest.csv", index=False)
    pd.DataFrame({"City": rows.city + ", Testland", "Traffic Index": rows.traffic_index,
                  "graph_file": rows.graph_path}).to_csv(root / "traffic_index.csv", index=False)
    return rows


def saved_run(root, name, rows, settings=DEFAULTS):
    directory = root / "outputs/graph_gnn" / name
    directory.mkdir(parents=True)
    rows.to_csv(directory / "comparison_manifest.csv", index=False)
    make_folds(rows, settings["cv_folds"]).to_csv(directory / "folds.csv", index=False)
    write_json(directory / "run.json", dict(manifest=rows.to_dict("records"), settings=settings))
    return directory


class ComparisonChecks(unittest.TestCase):
    def test_same_342_cities_and_stopping_groups_across_all_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            paths = []
            for name in ("graph_gnn", "graph_features", "graph_ordinal"):
                run = root / "outputs" / name / "run_test"
                run.mkdir(parents=True)
                experiment = dict(root=root, run=run, cohort=rows, folds=make_folds(rows, 5), settings=DEFAULTS)
                paths.append(enforce_shared_protocol(experiment, 342))
            self.assertEqual(len(set(paths)), 1)
            stopping = pd.read_csv(paths[0] / "stopping_splits.csv")
            outer = pd.read_csv(paths[0] / "folds.csv")
            for fold, table in stopping.groupby("outer_fold"):
                self.assertFalse(set(table.city_id) & set(outer.loc[outer.fold.eq(fold), "city_id"]))
                self.assertEqual(table.groupby("split_group").role.nunique().max(), 1)
            protocol = json.loads((paths[0] / "protocol.json").read_text())
            self.assertEqual(len(protocol["manifest"]), 342)

    def test_partial_cohorts_and_changed_outer_folds_fail_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            experiment = dict(root=root, run=root, cohort=rows.iloc[1:], folds=make_folds(rows, 5), settings=DEFAULTS)
            with self.assertRaisesRegex(ValueError, "every labeled city"):
                enforce_shared_protocol(experiment, 342)
            experiment["cohort"] = rows
            experiment["folds"].loc[0, "fold"] = (experiment["folds"].loc[0, "fold"] + 1) % 5
            with self.assertRaisesRegex(ValueError, "Outer folds"):
                enforce_shared_protocol(experiment, 342)
            with self.assertRaisesRegex(ValueError, "Expected 203"):
                enforce_shared_protocol(experiment, 203)

    def test_auto_skips_old_cohort_changed_graphs_and_split_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            saved_run(root, "old_203", rows.iloc[:203])
            self.assertIsNone(find_compatible_run(root, "graph_gnn", rows, DEFAULTS))
            matching = saved_run(root, "current_342", rows)
            changed = rows.copy()
            changed.loc[0, "graph_sha256"] = "changed_source"
            saved_run(root, "newer_but_changed", changed)
            saved_run(root, "different_seed", rows, dict(DEFAULTS, seed=43))
            self.assertEqual(find_compatible_run(root, "graph_gnn", rows, DEFAULTS), matching)
            folds = pd.read_csv(matching / "folds.csv")
            folds.loc[0, "fold"] = (folds.loc[0, "fold"] + 1) % 5
            folds.to_csv(matching / "folds.csv", index=False)
            self.assertIsNone(find_compatible_run(root, "graph_gnn", rows, DEFAULTS))


if __name__ == "__main__":
    unittest.main()
