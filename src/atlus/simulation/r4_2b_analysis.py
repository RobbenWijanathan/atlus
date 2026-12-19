"""Verify matched ledgers independently and compute bank-paired development contrasts."""

import csv
import io
from itertools import product
import json
import math
import zipfile
import numpy as np
from scipy.stats import t

from .r4_2b import ROOT, SEEDS, POLICIES, PAIR, plan, layout, matched, sample, Domain
from .r4_2b_radius import jobs
from .r4_panel import ROOT as LEGACY, REPORT, read, table
from .r4_verify import replay

SIGNS = np.array(list(product((-1, 1), repeat=len(SEEDS))))


def contrast(name, a, b, group="exploratory"):
    delta = np.asarray(b) - np.asarray(a)
    if delta.shape != (len(SEEDS),) or not np.isfinite(delta).all():
        raise ValueError("Missing bank")
    mean = delta.mean()
    half = t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / math.sqrt(len(delta))
    p = np.mean(np.abs(SIGNS @ delta / len(delta)) >= abs(mean) - 1e-12)
    return dict(
        name=name,
        group=group,
        before=np.mean(a),
        after=np.mean(b),
        delta=mean,
        lower=mean - half,
        upper=mean + half,
        positive=int((delta > 1e-10).sum()),
        negative=int((delta < -1e-10).sum()),
        flip_p=p,
        holm="",
        **{f"bank_{k}": v for k, v in zip(SEEDS, delta)},
    )


def adjust(rows):
    for group in ("spatial", "edit"):
        ordered = sorted((r for r in rows if r["group"] == group), key=lambda r: r["flip_p"])
        last = 0.0
        for i, row in enumerate(ordered):
            last = min(1.0, max(last, (len(ordered) - i) * row["flip_p"]))
            row["holm"] = last


def audit(radius=False):
    stem = "r4_2b_radius" if radius else "r4_2b_cases"
    cases = read(REPORT / (stem + ".csv"))
    root = LEGACY if radius else ROOT
    designs = jobs() if radius else list(plan())
    if len(set(r["key"] for r in cases)) != len(designs):
        raise ValueError("Missing or duplicated run")
    refs, results = {}, []
    for row, job in zip(cases, designs, strict=True):
        if any(row[k] != str(v) for k, v in job.items()):
            raise ValueError("Registry drift")
        paired, points, loss = replay(root, row)
        seed, km, n = job["seed"], job["km"], job["offered"]
        arm = job.get("arm", "area")
        if not radius and row["graph"] != layout(km, job["side"], job["removed"]).digest:
            raise ValueError("Graph mismatch")
        if (arm, seed) not in refs:
            offers = sample(Domain.square(10.0), "inbound", seed, 2000 if radius else 500)
            if arm != "area":
                offers = matched(offers, 10.0, arm == "survivor")
            refs[arm, seed] = np.column_stack(
                (offers.xy.reshape(-1, 4) / 10, offers.scheduled, offers.speeds, offers.strata)
            )
        np.testing.assert_allclose(paired, refs[arm, seed][:n], atol=1e-8, rtol=0)
        with zipfile.ZipFile(root / (row["key"] + ".zip")) as z:
            r = json.loads(z.read("result.json"))
            ledger = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
        if r["counts"].get("coincident", 0) or r["counts"].get("no_path", 0):
            raise ValueError("Unexpected zero route")
        if arm != "area" and (r["routed"] != n or abs(loss["walk_loss"]) > 1e-9):
            raise ValueError("Unmatched on-road run")
        # If no larger radius was run, verify all endpoints were already covered.
        if not radius and arm == "area" and n == 20 * km**2:
            maximum = 0.475 * km * 1000 / (job["side"] - 1)
            if job["radius"] >= maximum:
                if r["routed"] != n or any(
                    max(float(a["walk_start"]), float(a["walk_end"])) > maximum + 1e-5
                    for a in ledger
                ):
                    raise ValueError("Invalid radius equivalence")
        if r["warnings"]:
            raise ValueError("Review SUMO warnings")
        results.append(
            dict(
                job,
                key=row["key"],
                graph=row["graph"],
                points=points.mean(),
                prefix125=points[:125].mean(),
                coverage=r["coverage"],
                conditional=r["conditional_service"],
                no_walk=points.mean() + loss["walk_loss"],
                routed=r["routed"],
                warnings=r["conversion_warnings"],
                backlog=r["backlog_4200"],
                horizon=r["horizon"],
                arrived=r["counts"].get("arrived", 0),
                **{f"u{c}": r["utilities"][str(c)] / n for c in (3, 4, 5)},
                **loss,
            )
        )
    table(REPORT / (stem + "_audit.csv"), results)
    return results


def analyze(records):
    lookup = {
        (
            r["km"],
            r["side"],
            r["offered"],
            r["seed"],
            r["policy"],
            r["removed"],
            r["arm"],
            r["radius"],
        ): r
        for r in records
    }
    base = (2.5, 5, 125)

    def values(design=base, arm="area", radius=500, metric="points", policies=PAIR, removed=0):
        km, side, n = design
        if arm != "area":
            radius = 0
        elif n == 20 * km**2:
            bound = 0.475 * km * 1000 / (side - 1)
            if bound <= min(radius, 500):
                radius = 500
        return np.array(
            [
                np.mean([lookup[km, side, n, s, p, removed, arm, radius][metric] for p in policies])
                for s in SEEDS
            ]
        )

    out = []
    for arm in ("area", "corridor"):
        for name, target in [
            ("stretch", (5.0, 5, 125)),
            ("infill", (2.5, 9, 125)),
            ("growth", (5.0, 9, 125)),
            ("stretch_density", (5.0, 5, 500)),
            ("growth_density", (5.0, 9, 500)),
        ]:
            out.append(
                contrast(
                    name + "_" + arm,
                    values(arm=arm),
                    values(target, arm),
                    "spatial" if target[2] == 125 else "exploratory",
                )
            )
        for side in (5, 9):
            out.append(
                contrast(
                    f"load_{side}_{arm}",
                    values((5.0, side, 125), arm),
                    values((5.0, side, 500), arm, metric="prefix125"),
                )
            )
    for km, n in [(2.5, 125), (5.0, 500)]:
        for radius, metric in product((250, 500, 1000), ("u3", "points", "u5", "no_walk")):
            out.append(
                contrast(
                    f"dense_{km}_{radius}_{metric}",
                    values((km, 5, n), radius=radius, metric=metric),
                    values((km, 9, n), radius=radius, metric=metric),
                )
            )
    for label, policies in [
        ("priority", POLICIES[:4]),
        ("signals", POLICIES[4:]),
        ("all", POLICIES),
    ]:
        for arm, radius in [("area", 250), ("area", 500), ("survivor", 0)]:
            for metric in ("u3", "points", "u5", "no_walk"):
                opts = dict(arm=arm, radius=radius, metric=metric, policies=policies)
                primary = label != "all" and radius == 500 and metric == "points"
                out.append(
                    contrast(
                        f"edit_{label}_{arm}_{radius}_{metric}",
                        values(**opts),
                        values(**opts, removed=1),
                        "edit" if primary else "exploratory",
                    )
                )
    for p in POLICIES:
        out.append(contrast("edit_" + p, values(policies=[p]), values(policies=[p], removed=1)))
    adjust(out)
    table(REPORT / "r4_2b_effects.csv", out)
    return out


def radius_analysis(records):
    index = {(r["family"], r["seed"], r["radius"]): r for r in records}
    diffs = {}
    out = []
    for radius, metric in product((250, 500, 1000), ("u3", "points", "u5", "no_walk", "coverage")):
        a, b = [np.array([index[f, s, radius][metric] for s in SEEDS]) for f in ("ring", "mesh")]
        diffs[radius, metric] = b - a
        out.append(contrast(f"mesh_minus_ring_{radius}_{metric}", a, b))
    for metric in ("u3", "points", "u5", "no_walk"):
        out.append(contrast("interaction_" + metric, diffs[250, metric], diffs[500, metric]))
    table(REPORT / "r4_2b_rank.csv", out)
    return out


if __name__ == "__main__":
    analyze(audit())
    radius_analysis(audit(True))
