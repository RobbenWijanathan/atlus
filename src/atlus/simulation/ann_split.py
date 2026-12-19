"""Prospective ANN evaluation roles. Never read simulation outcomes to assign roles."""

from collections import Counter
from hashlib import sha256
from .assess_geometry import read
from .geometry import REPORT, table


def partition(rows):
    if len(rows) != 342 or len({r["city_id"] for r in rows}) != 342:
        raise ValueError("Incomplete catalog")
    confirm = {r["group"] for r in rows if r["split"] == "confirmation"}
    pilot = {r["group"] for r in rows if r["pilot"] == "True"}
    development = {r["group"] for r in rows if r["split"] == "development"}
    if confirm & development or not pilot <= development or len(pilot) != 24:
        raise ValueError("Inconsistent pilot or metro grouping")
    eligible = {r["group"] for r in rows if r["supported"] == "True"}
    order = sorted(
        (development & eligible) - pilot, key=lambda g: sha256(("ANN-v1/" + g).encode()).hexdigest()
    )
    if len(order) != 204:
        raise ValueError("Revisit split design after eligibility change")
    roles = {g: ("confirmation", "", "") for g in confirm}
    roles.update({g: ("pilot_train", "", "") for g in pilot})
    roles.update({g: ("calibration", "", "") for g in order[:40]})
    roles.update({g: ("development", i % 5 + 1, i + 1) for i, g in enumerate(order[40:])})
    result = []
    for row in sorted(rows, key=lambda r: r["city_id"]):
        role, fold, order_id = roles.get(row["group"], ("coverage_only", "", ""))
        result.append(
            dict(
                city_id=row["city_id"],
                group=row["group"],
                role=role,
                outer_fold=fold,
                acquisition_order=order_id,
                static_support=row["supported"],
                original_split=row["split"],
            )
        )
    return result


if __name__ == "__main__":
    assigned = partition(read(REPORT / "geometry_cohort.csv"))
    table(REPORT / "ann_split_v1.csv", assigned)
    print(Counter((r["role"], r["static_support"]) for r in assigned))
