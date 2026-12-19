"""Checks for the external label inventory's historical-exposure rule."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from atlus.traffic_index_external_labels import city_country, label_inventory


class ExternalLabelTests(unittest.TestCase):
    def test_legacy_city_does_not_count_as_independent(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            original = directory / "original.csv"
            legacy = directory / "legacy.csv"
            original.write_text("City\n\"London, United Kingdom\"\n", encoding="utf-8")
            legacy.write_text("City\n\"Lagos, Nigeria\"\n", encoding="utf-8")
            (directory / "numbeo-2026-mid.html").write_text(
                '<table id="t2"><tr><td></td><td><a>Lagos, Nigeria</a></td><td>348.5</td></tr>'
                '<tr><td></td><td><a>Tijuana, Mexico</a></td><td>171.9</td></tr></table>',
                encoding="utf-8",
            )
            rows = label_inventory(directory, [original, legacy])
            self.assertEqual([row["new_name"] for row in rows], [False, True])
            self.assertEqual(rows[1]["traffic_index"], 171.9)

    def test_normalized_country_and_city_alias(self):
        self.assertEqual(city_country("Eskişehir, Türkiye"), city_country("Eskisehir, Turkey"))


if __name__ == "__main__":
    unittest.main()
