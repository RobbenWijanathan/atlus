"""Draw a reproducible common-volume OD sample per city for later network matching."""

import argparse
from csv import DictReader, writer
import hashlib
from pathlib import Path

import numpy as np

from atlus.data import file_hash, write_json


def sample(data, city_id, volume, seed):
    if volume < 1:
        raise ValueError("Expected positive trip count")
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(f"{city_id}/{seed}".encode()).digest()[:8])
    )
    weights = data["probabilities"]
    pairs = rng.choice(weights.size, volume, p=weights.ravel())
    i, j = np.unravel_index(pairs, weights.shape)
    first, last = data["origins"][i], data["destinations"][j]
    if np.any(first == last):
        raise ValueError("Intrazonal journey")
    nodes, xy = data["nodes"], data["lonlat"]
    departures = sorted(rng.integers(0, 3600, size=volume))
    return [
        (f"{city_id}_{k}", int(time), str(nodes[u]), str(nodes[v]), *xy[u], *xy[v])
        for k, (u, v, time) in enumerate(zip(first, last, departures))
    ]


def export(root, output, volume, seed):
    rows = list(DictReader((root / "coverage.csv").open(encoding="utf8")))
    if len({r["city_id"] for r in rows}) != 342 or len(rows) != 342:
        raise ValueError("Expected the entire catalog")
    output.mkdir(parents=True)
    hashes = {}
    for row in rows:
        city = row["city_id"]
        path = root / city / "demand.npz"
        if file_hash(path) != row["artifact_sha256"]:
            raise ValueError(f"Input changed for {city}")
        with np.load(path) as data:
            requests = sample(data, city, volume, seed)
        file = output / (city + ".csv")
        with file.open("w", encoding="utf8", newline="") as stream:
            w = writer(stream)
            w.writerow(
                [
                    "request_id",
                    "scheduled_s",
                    "from_osm_node",
                    "to_osm_node",
                    "from_lon",
                    "from_lat",
                    "to_lon",
                    "to_lat",
                ]
            )
            w.writerows(requests)
        hashes[city] = file_hash(file)
    write_json(
        output / "manifest.json",
        dict(
            seed=seed,
            trips_per_city=volume,
            duration_s=3600,
            scope="Controlled demand only. OSM nodes require mapping to verified SUMO edges.",
            coverage=file_hash(root / "coverage.csv"),
            source=file_hash(__file__),
            files=hashes,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--volume", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    export(args.source, args.output, args.volume, args.seed)
