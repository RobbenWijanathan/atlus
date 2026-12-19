"""Join major-road results, archive availability and detailed runs without pooling scores."""

import argparse
import csv
import json
from pathlib import Path

from atlus.data import file_hash
from .tiles import ROOT, catalog


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def coverage(major, streets, runs, output, observations=None):
    speeds = (
        {r["city_id"]: r["center_speed"] for r in read_csv(observations)} if observations else {}
    )
    rows = catalog()
    results = read_csv(major / "coverage.csv")
    by_city = {row["city_id"]: row for row in results}
    if len(results) != len(rows) or set(by_city) != {r["city_id"] for r in rows}:
        raise ValueError("Major-road coverage differs from catalog")
    sources = json.loads((streets / "sources.json").read_text())
    records = []
    for row in rows:
        city = row["city_id"]
        source = sources[city]
        record = dict(
            by_city[city],
            archive=source.get("archive", ""),
            street_status=source["status"],
            street_matched="",
            street_routed="",
            street_arrived="",
            restriction_warnings="",
            street_collisions="",
            street_teleports="",
            street_speed_kmh="",
            center_speed_kmh=speeds.get(city, ""),
        )
        paths = [run / city for run in runs if (run / city / "result.json").exists()]
        if len(paths) > 1:
            raise ValueError(f"Multiple detailed runs for {city}")
        if paths:
            path = paths[0]
            detailed = json.loads((path / "result.json").read_text())
            if detailed["city_id"] != city or source["status"] != "extracted":
                raise ValueError(f"Source mismatch for {city}")
            if detailed["status"] != "error":
                if file_hash(streets / city / "roads.osm") != detailed["osm_sha256"]:
                    raise ValueError(f"Extract changed for {city}")
                matches = read_csv(path / "matches.csv")
                if (
                    len(matches) != detailed["requested"]
                    or len({m["request_id"] for m in matches}) != len(matches)
                    or sum(m["status"] == "matched" for m in matches) != detailed["matched"]
                    or not 0 <= detailed["arrived"] <= detailed["routed"] <= detailed["matched"]
                ):
                    raise ValueError(f"Inconsistent matching for {city}")
            record["street_status"] = detailed["status"]
            for key in ("matched", "routed", "arrived", "collisions", "teleports", "speed_kmh"):
                record["street_" + key] = detailed.get(key, "")
            log = path / "netconvert.log"
            if log.exists():
                lines = log.read_text(encoding="utf8").lower().splitlines()
                record["restriction_warnings"] = any(
                    "warning:" in line and "restriction" in line for line in lines
                )
        records.append(record)
    with output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--major", type=Path, default=ROOT / "major")
    p.add_argument("--streets", type=Path, default=ROOT / "streets")
    p.add_argument("--observations", type=Path, default=ROOT / "v2" / "coverage.csv")
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, default=ROOT / "simulation_coverage.csv")
    args = p.parse_args()
    coverage(args.major, args.streets, args.runs, args.output, args.observations)
