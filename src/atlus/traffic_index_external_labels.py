"""Audit dated Numbeo ranking snapshots against original and legacy labels."""

import csv
from html.parser import HTMLParser
from pathlib import Path

from atlus.traffic_index_mode_share import normalized

class RankingTable(HTMLParser):
    """Read a single published edition's ranking table."""
    def __init__(self):
        super().__init__()
        self.in_table = False
        self.current = []
        self.value = None
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == "table" and dict(attrs).get("id") == "t2":
            self.in_table = True
        if self.in_table and tag == "tr":
            self.current = []
        if self.in_table and tag == "td":
            self.value = []

    def handle_data(self, text):
        if self.value is not None:
            self.value.append(text)

    def handle_endtag(self, tag):
        if self.in_table and tag == "td" and self.value is not None:
            self.current.append("".join(self.value).strip())
            self.value = None
        if self.in_table and tag == "tr" and len(self.current) >= 3:
            self.rows.append((self.current[1], float(self.current[2])))
        if self.in_table and tag == "table":
            self.in_table = False


def city_country(label):
    values = [normalized(value) for value in label.split(",")]
    return values[0], {"turkiye": "turkey", "us": "unitedstates"}.get(values[-1], values[-1])


def label_inventory(source, paths):
    prior = set()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            prior.update(city_country(row["City"]) for row in csv.DictReader(file))
    result = []
    for path in sorted(source.glob("numbeo-*.html")):
        parser = RankingTable()
        parser.feed(path.read_text(encoding="utf-8"))
        if not parser.rows:
            raise ValueError(f"Ranking table missing: {path}")
        edition = path.stem.removeprefix("numbeo-")
        for label, value in parser.rows:
            result.append({"edition": edition, "label": label, "traffic_index": value,
                           "new_name": city_country(label) not in prior})
    return result


if __name__ == "__main__":
    source = Path("dataset/outputs/traffic-index-accuracy/external-validation/source")
    rows = label_inventory(source, [Path("dataset/numbeo_traffic_index.csv"),
                                    Path("dataset/raw/legacy_traffic_index.csv")])
    with (source / "label_inventory.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for edition in sorted({row["edition"] for row in rows}):
        edition_rows = [row for row in rows if row["edition"] == edition]
        new = [row for row in edition_rows if row["new_name"]]
        print(edition, len(edition_rows), len(new), [(row["label"], row["traffic_index"]) for row in new])
