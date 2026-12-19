"""Freeze C1 before collecting labels. Splits are assigned to roots, never to runs."""

from collections import Counter
import json
import math
import random
import hashlib
import numpy as np
import shapely as sh
from .c1_sources import ROOT, save, d

SPLITS = ("train", "validation", "calibration", "test")
EDGES = (0.25, 1, 2.5, 5, 10, 20, 50, 100, 150)
QUOTA = (
    (38, 5, 2, 5),
    (56, 8, 3, 8),
    (56, 7, 5, 7),
    (56, 8, 3, 8),
    (56, 7, 5, 7),
    (56, 8, 3, 8),
    (38, 5, 2, 5),
    (19, 2, 2, 2),
)
SIDES = ((3, 14), (5, 25), (7, 40), (10, 60), (15, 95), (24, 155), (40, 250), (65, 410))
FAMILIES = ("grid", "organic", "hierarchy", "mixed", "radial")
PATTERNS = ("inbound", "distributed", "local", "cross")
DENSITY = (1, 2, 4, 8, 16)


def seed(name):
    return int(hashlib.sha256(("C1/" + name).encode()).hexdigest()[:8], 16)


def synthetic(block=0):
    for band, quota in enumerate(QUOTA):
        lo, hi = EDGES[band : band + 2]
        a, b = SIDES[band]
        for split, n in zip(SPLITS, quota):
            rng = random.Random(seed(f"{block}/{band}/{split}"))
            sizes = list(range(n))
            rng.shuffle(sizes)
            for j in range(n):
                key = f"s{block:02d}-{band}-{split}-{j:03d}"
                km = lo * (hi / lo) ** ((sizes[j] + rng.random()) / n)
                side = round(a * (b / a) ** ((j + rng.random()) / n))
                yield dict(
                    id=key,
                    group=key,
                    kind="synthetic",
                    split=split,
                    band=band,
                    km=km,
                    area=km**2,
                    design=dict(
                        family=FAMILIES[(j + band + block) % 5],
                        side=side,
                        km=km,
                        seed=seed(key),
                        redundancy=rng.uniform(0.16, 1),
                        one_way=rng.uniform(0, 0.045),
                        crossings=rng.randint(1, side),
                    ),
                )


def real(rows):
    for r in rows:
        city = r["city"]
        path = ROOT / "sources" / (city + ".npz")
        meta = json.loads(path.with_suffix(".json").read_bytes())
        if meta["source"] != r or meta["hash"] != d.sha(path):
            raise ValueError("Input changed")
        with np.load(path) as z:
            poly = sh.from_wkb(bytes.fromhex(str(z["polygon"])))
        data = dict(group=r["group"], split=r["split"], city=city, source=meta["hash"])
        yield dict(
            data,
            id=city + "-full",
            kind="full",
            km=math.sqrt(meta["km2"]),
            area=meta["km2"],
            band=-1,
        )
        x, y, X, Y = poly.bounds
        for band, num in enumerate((3, 3, 3, 2, 2, 2, 1)):
            lo, hi = EDGES[band : band + 2]
            for j in range(num):
                key = f"{city}-{band}-{j}"
                rng = random.Random(seed(key))
                km = lo * (hi / lo) ** ((j + rng.random()) / num)
                h = km * 500
                if km * km > meta["km2"] or min(X - x, Y - y) < 2 * h:
                    continue
                for _ in range(80):
                    u, v = rng.uniform(x + h, X - h), rng.uniform(y + h, Y - h)
                    box = sh.box(u - h, v - h, u + h, v + h)
                    if poly.covers(box):
                        yield dict(
                            data, id=key, kind="crop", km=km, area=km**2, band=band, center=[u, v]
                        )
                        break


def check(rows):
    owners = {}
    for r in rows:
        if owners.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError("Group crosses splits")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated identifier")
    for i, quota in enumerate(QUOTA):
        sizes = Counter(r["split"] for r in rows if r["kind"] == "synthetic" and r["band"] == i)
        if tuple(sizes[k] for k in SPLITS) != quota:
            raise ValueError("Scale imbalance")


def main():
    source = json.loads((ROOT / "sources.json").read_bytes())
    for i, r in enumerate(source):
        p = sh.from_wkb(bytes.fromhex(r["wkb"]))
        for q in source[:i]:
            if (
                q["split"] != r["split"]
                and p.intersection(sh.from_wkb(bytes.fromhex(q["wkb"]))).area > 0
            ):
                raise ValueError("Urban footprint overlap")
    rows = list(real(source)) + list(synthetic())
    check(rows)
    for r in rows:
        r["pattern"] = PATTERNS[seed(r["id"] + "/pattern") % 4]
        r["loads"] = [max(32, round(50 * r["km"])) * m for m in DENSITY]
        r["seeds"] = [seed(r["id"] + "/bank/" + str(i)) for i in range(2)]
        r["policy"] = "PFA"
    path = ROOT / "plan.json"
    if path.exists() and json.loads(path.read_bytes()) != rows:
        raise ValueError("Immutable plan exists")
    save(path, rows)
    print(Counter((r["kind"], r["split"]) for r in rows), d.sha(path))


if __name__ == "__main__":
    main()
