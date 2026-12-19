"""Post hoc paired decomposition using original area trips, no reassignment."""

from collections import defaultdict
import csv
import io
import zipfile
import numpy as np
import shapely as sh
from .r4_2b import layout, ROOT, SEEDS, POLICIES, REPORT, table
from .plan_inbound_v2 import read
from .policy_v2 import realize


def trips(row):
    g = layout(2.5, 5, int(row["removed"]))
    roads = np.array([sh.LineString(r.points) for r in g.roads])
    with zipfile.ZipFile(ROOT / (row["key"] + ".zip")) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
    if not all(x["status"] == "arrived" for x in rows):
        raise ValueError("Cannot decompose times of incomplete journeys")

    def values(field):
        return np.array([float(r[field]) for r in rows])

    xy = np.column_stack(
        [values(k) for k in ("id", "x0", "y0", "x1", "y1", "scheduled", "speed_factor")]
    )
    snapped = np.column_stack(
        [
            sh.get_coordinates(
                sh.line_interpolate_point(roads[values(k).astype(int)], values("offset_" + k))
            )
            for k in ("start", "end")
        ]
    )
    vehicle = values("arrival") - values("scheduled")
    return (
        xy,
        snapped,
        dict(
            score=values("u4"),
            vehicle_seconds=vehicle,
            walk_seconds=values("seconds") - vehicle,
            route_m=values("route_m"),
        ),
    )


def main():
    cases = {
        (int(r["seed"]), r["policy"], int(r["removed"])): r
        for r in read(REPORT / "r4_2b_cases.csv")
        if (r["km"], r["side"], r["arm"], r["radius"]) == ("2.5", "5", "area", "500")
    }
    output = []
    for seed in SEEDS:
        for kind, codes in [("priority", POLICIES[:4]), ("signals", POLICIES[4:])]:
            effects = defaultdict(list)
            changed = None
            for code in codes:
                a, x, parent = trips(cases[seed, code, 0])
                b, y, child = trips(cases[seed, code, 1])
                np.testing.assert_array_equal(a, b)
                moved = np.max(abs(x - y), axis=1) > 1e-6
                if changed is not None:
                    np.testing.assert_array_equal(changed, moved)
                changed = moved
                for key in parent:
                    effects[key].append(child[key] - parent[key])
            for name, mask in [
                ("moved", changed),
                ("same", ~changed),
                ("all", np.ones_like(changed)),
            ]:
                n = int(mask.sum())
                row = dict(seed=seed, controls=kind, endpoints=name, n=n)
                for key, delta in effects.items():
                    row[key] = np.asarray(delta)[:, mask].mean() if n else ""
                row["points_contributed"] = np.mean(effects["score"], axis=0)[mask].sum() / len(
                    mask
                )
                output.append(row)
    table(REPORT / "r4_2b_mechanisms.csv", output)
    for removed in (False, True):
        g = layout(2.5, 5, removed)
        policy = realize(g, "SHA")
        print(removed, len(g.roads), len(policy.layout.signals), sum(policy.layout.major))
    for kind in ("priority", "signals"):
        for name in ("moved", "same", "all"):
            rows = [r for r in output if r["controls"] == kind and r["endpoints"] == name]
            total = sum(r["n"] for r in rows)
            print(
                kind,
                name,
                total,
                {
                    key: round(sum(r[key] * r["n"] for r in rows if r["n"]) / total, 3)
                    for key in ("score", "walk_seconds", "vehicle_seconds", "route_m")
                },
                round(float(np.mean([r["points_contributed"] for r in rows])), 3),
            )


if __name__ == "__main__":
    main()
