"""Independent replay of saved service cases. Check paired prefixes and attribute score losses."""

import csv
from collections import defaultdict
import hashlib
import io
import json
import math
import zipfile
import numpy as np
from .r4_panel import ROOT, REPORT, read, table
from .r4_profile import ROOT as PROFILE


def replay(root, row):
    with zipfile.ZipFile(root / (row["key"] + ".zip")) as z:
        if z.testzip():
            raise ValueError("CRC")
        result = json.loads(z.read("result.json"))
        raw = z.read("ledger.csv")
        if hashlib.sha256(raw).hexdigest() != result["ledger_sha"]:
            raise ValueError("Ledger digest")
        for k in (
            "key",
            "policy",
            "workload",
            "seed",
            "offered",
            "graph",
            "protocol",
            "radius",
            "density",
        ):
            if k in row and str(result[k]) != row[k]:
                raise ValueError("Manifest mismatch")
    n = result["offered"]
    arr = list(csv.DictReader(io.StringIO(raw.decode())))
    if [int(r["id"]) for r in arr] != list(range(n)):
        raise ValueError("Missing, reordered or duplicate requests")

    def column(k):
        return np.array([float(r[k]) for r in arr])

    xy = np.column_stack([column(k) for k in ("x0", "y0", "x1", "y1")])
    m = np.linalg.norm(xy[:, :2] - xy[:, 2:], axis=1)
    ref = 3600 * m / 40000
    depart, arrival, scheduled = map(column, ("depart", "arrival", "scheduled"))
    if (ref <= 0).any() or (scheduled + 5 * ref >= result["horizon"]).any():
        raise ValueError("Invalid horizon or distance")
    arrived = arrival >= 0
    motion = np.where(arrived, arrival - depart, np.inf)
    road = np.where(arrived, arrival - scheduled, np.inf)
    walked = np.array(
        [
            float(r["walk_start"]) + float(r["walk_end"]) if r["status"] == "arrived" else 0.0
            for r in arr
        ]
    )
    total = road + walked / (5000 / 3600)

    def points(t, c=4):
        return np.clip(100 * (c * ref - t) / ((c - 1) * ref), 0, 100)

    for c in (3, 4, 5):
        np.testing.assert_allclose(points(total, c), column("u" + str(c)), atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            points(total, c).sum(), result["utilities"][str(c)], atol=1e-7, rtol=0
        )
    service = points(total)
    np.testing.assert_allclose(service.mean(), float(row["points"]), atol=1e-8, rtol=0)
    # Mutually exclusive loss terms on the offered denominator, in points.
    losses = dict(
        access_loss=100 * result["counts"].get("unsnappable", 0) / n,
        no_route_loss=100 * sum(result["counts"].get(k, 0) for k in ("no_path", "coincident")) / n,
        incomplete_loss=100
        * sum(result["counts"].get(k, 0) for k in ("unfinished", "not_inserted"))
        / n,
        movement_loss=100 * arrived.mean() - points(motion).mean(),
        insertion_loss=(points(motion) - points(road)).mean(),
        walk_loss=(points(road) - service).mean(),
    )
    if not math.isclose(sum(losses.values()) + service.mean(), 100, abs_tol=1e-8):
        raise ValueError("Loss decomposition")
    # Phase 3 square cases store the width. Polygon cases record their area.
    scale = math.sqrt(result["km2"]) if "km2" in result else result["km"]
    paired = np.column_stack((xy / scale, scheduled, column("speed_factor"), column("stratum")))
    return paired, service, losses


def audit(name, root):
    cases = read(REPORT / (name + ".csv"))
    streams = defaultdict(list)
    out = []
    for row in cases:
        paired, scores, loss = replay(root, row)
        key = (row.get("parent"), row["seed"], row.get("workload"))
        record = dict(**row, **loss)
        streams[key].append((paired, scores, record))
        out.append(record)
    for group in streams.values():
        master = max(group, key=lambda x: len(x[0]))[0]
        n = min(len(v[0]) for v in group)
        for paired, scores, row in group:
            np.testing.assert_allclose(master[: len(paired)], paired, rtol=0, atol=1e-8)
            row["prefix"] = n
            row["prefix_points"] = scores[:n].mean()
    table(REPORT / (name + "_audit.csv"), out)
    print(name, len(out), sum(int(r["offered"]) for r in out), len(streams))


if __name__ == "__main__":
    audit("r4_profile", PROFILE)
    audit("r4_edit", PROFILE)
    audit("r4_radius", ROOT)
    audit("r4_scale_pilot", ROOT)
