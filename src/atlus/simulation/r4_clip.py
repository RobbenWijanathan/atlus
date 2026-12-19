"""Stage independent city extracts without changing frozen street archives."""

import hashlib
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import osmium

from .r4_fetch import OUT, DIGESTS
from .streets import clip
from .geometry import table
from .plan_inbound_v2 import REPORT, read
from .scale_streets import EXTRA, MAJOR


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(path):
    counts = dict(major=0, local=0, other=0)
    for way in (
        osmium.FileProcessor(str(path))
        .with_locations("sparse_mem_array")
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    ):
        k = way.tags.get("highway")
        if k is None:
            continue
        if any(not n.location.valid() for n in way.nodes):
            raise ValueError("Missing node reference")
        counts["major" if k in MAJOR else "local" if k in EXTRA else "other"] += 1
    if min(counts["major"], counts["local"]) == 0:
        raise ValueError("Missing road class")
    return counts


def main():
    inventory = read(REPORT / "r4_sources.csv")
    rows = []
    for meta in sorted(OUT.glob("*.osm.json")):
        record = json.loads(meta.read_bytes())
        source = meta.with_suffix(".pbf")
        pinned = {
            f"https://download.geofabrik.de/{region}/{source.name}": sha
            for region, sha in DIGESTS.items()
            if region.split("/")[-1] + "-250101.osm.pbf" == source.name
        }
        if (
            digest(source) != record["sha256"]
            or pinned.get(record["url"]) != record["sha256"]
            or record["snapshot"] != "2025-01-01T21:21:00Z"
        ):
            raise ValueError("Source mismatch")
        boxes = {
            r["city"]: tuple(float(r[k]) for k in ("west", "south", "east", "north"))
            for r in inventory
            if r["historical_probe"] == record["url"]
        }
        fingerprint = hashlib.sha256(
            json.dumps([boxes, record], sort_keys=True).encode()
        ).hexdigest()
        target = OUT / fingerprint
        alternate = OUT.parent / "direct" / fingerprint
        if not target.exists() and alternate.exists():
            target = alternate
        if not target.exists():
            with TemporaryDirectory(dir=OUT) as tmp:
                stage = Path(tmp) / "cities"
                stage.mkdir()
                counts = clip(source, boxes, stage)
                if not boxes or not all(counts.values()):
                    raise ValueError("Empty city extract")
                stage.rename(target)
        for city in boxes:
            path = target / city / "roads.osm"
            row = dict(
                city=city,
                source=record["url"],
                snapshot=record["snapshot"],
                archive_sha256=record["sha256"],
                path=path.as_posix(),
                sha256=digest(path),
                **inspect(path),
            )
            rows.append(row)
            print(city, row["major"], row["local"], flush=True)
    if not rows:
        raise ValueError("No source archives")
    dest = REPORT / "r4_extracts.csv"
    if dest.exists():
        old = {r["city"] for r in read(dest)}
        if not old.issubset({r["city"] for r in rows}):
            raise ValueError("Would drop existing extracts")
    table(dest.with_suffix(".partial"), rows)
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    main()
