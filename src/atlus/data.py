"""Shared city IDs, name normalization, and reproducible file fingerprints."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path



def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def normalize_name(value):
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def city_identity(label):
    parts = [part.strip() for part in label.split(",")]
    if len(parts) < 2 or any(not part for part in parts):
        raise ValueError(f"Expected city, optional region, country: {label!r}")
    return "__".join(normalize_name(part) for part in parts)
