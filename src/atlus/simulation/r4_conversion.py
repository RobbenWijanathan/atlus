"""Check network conversion independently of traffic outcomes."""

from tempfile import TemporaryDirectory
from pathlib import Path
from .r4_layouts import Design, build, FAMILIES, POLICIES, realize, table, REPORT
from .net_v2 import convert


def main():
    rows = []
    for family in FAMILIES:
        for direction in (0.0, 0.85):
            d = Design(family, 10, 10, redundancy=0.65, one_way=direction, crossings=3)
            g = build(d)
            for code in POLICIES:
                policy = realize(g, code)
                with TemporaryDirectory() as tmp:
                    stats, _ = convert(g, policy, Path(tmp))
                rows.append(
                    dict(
                        family=family,
                        one_way=direction,
                        policy=code,
                        graph=g.digest,
                        warnings=stats["warnings"],
                    )
                )
    table(REPORT / "r4_conversion.csv", rows)


if __name__ == "__main__":
    main()
