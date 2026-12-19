"""Plot uncertainty by city directly from the estimates table."""

from html import escape

from .geometry import REPORT, catalog
from .assess_geometry import read


def chart():
    rows = read(REPORT / "reliability_estimates.csv")
    by_id = {(r["city_id"], r["metric"]): r for r in rows}
    names = {r["city_id"]: r["city"].split(" (")[0] for r in catalog()}
    order = sorted(
        (c for c, k in by_id if k == "4000"), key=lambda c: -float(by_id[c, "4000"]["mean"])
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 1010" width="1120" height="1010">',
        '<rect width="1120" height="1010" fill="#f8fafc"/>',
        '<g font-family="Segoe UI, Arial, sans-serif" fill="#19334a">',
    ]

    def label(x, y, s, size=15, bold=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{600 if bold else 400}">{escape(s)}</text>'
        )

    label(30, 46, "How reproducible are inbound traffic scores?", 28, True)
    label(
        30,
        77,
        "24 development maps   /   5 journey samples × 2 simulator seeds per load   /   Score out of 100",
        16,
    )
    label(30, 125, "City", 17, True)
    for x, n in [(205, "1,000"), (660, "4,000")]:
        label(x, 125, n + " requests per hour", 17, True)
        for tick in (0, 25, 50, 75, 100):
            pos = x + tick * 3.05
            label(pos - 6, 151, str(tick), 13)
            out.append(f'<path d="M{pos},161 v768" stroke="#d6e1e9"/>')
    for i, c in enumerate(order):
        y = 176 + 32 * i
        label(30, y + 5, names[c], 15)
        out.append(f'<path d="M30,{y + 16} h1060" stroke="#e6ecf0"/>')
        for x, k in [(205, "1000"), (660, "4000")]:
            row = by_id[c, k]
            m, h = float(row["mean"]), float(row["half_width"])
            color = "#007065" if h <= 2 else "#ac4517"
            cx = x + m * 3.05
            out.append(
                f'<path d="M{cx - h * 3.05},{y} h{h * 6.10}" stroke="{color}" stroke-width="3"/>'
            )
            out.append(f'<circle cx="{cx}" cy="{y}" r="4.5" fill="{color}"/>')
            label(x + 325, y + 5, f"{m:.1f} ± {h:.1f}", 14)
    label(
        30,
        960,
        "Dots show means. Bars show approximate 95% intervals across five independent journey samples.",
        15,
    )
    label(
        30,
        986,
        "Teal marks half-widths ≤2 points. Orange marks wider intervals. Precision does not imply high service quality.",
        15,
    )
    out.append("</g></svg>")
    (REPORT / "reliability.svg").write_text("\n".join(out), encoding="utf8")


if __name__ == "__main__":
    chart()
