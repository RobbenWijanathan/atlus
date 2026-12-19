"""Draw the E2 map from the saved GeoJSON and paired run table (Pillow)."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ink, muted, good, bad = "#142f42", "#486374", "#06766d", "#b64528"


def render(folder, target):
    img = Image.new("RGB", (1250, 780), "#f1f5f6")
    draw = ImageDraw.Draw(img)

    def label(x, y, text, size=18, color=ink, bold=False, anchor="lm"):
        font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
        draw.text((x, y), text, font=font, fill=color, anchor=anchor)

    label(
        38,
        36,
        "ATLUS    /    E2     •     KINGSLAND ROAD, LONDON     /     SYNTHETIC TRAFFIC",
        17,
        muted,
        True,
    )
    label(36, 82, "A two-second shift at Middleton Road", 38, ink, True)
    draw.rounded_rectangle((32, 126, 595, 717), 16, "white")
    draw.rounded_rectangle((615, 126, 1218, 717), 16, "white")
    label(58, 158, "Journey time saved by entry gate", 23, ink, True)
    label(58, 191, "100% demand   •   seconds per trip   •   north up", 17, muted)
    features = json.loads((folder / "impact_100.geojson").read_text())["features"]

    def xy(point):
        return 370 + (point[0] + 0.0766) * 39000, 237 + (51.5441 - point[1]) * 62900

    for f in features:
        draw.line([xy(p) for p in f["geometry"]["coordinates"]], "#b3c6ce", 5)
    names = dict(
        N="Kingsland north",
        S="Kingsland south",
        P="St Peter’s Way",
        E="Englefield",
        M="Middleton",
        D="Downham",
        R="Richmond",
    )
    for f in features:
        props = f["properties"]
        if props["role"] != "in":
            continue
        key, delta = props["gate"], props["seconds_saved"]
        x, y = xy(f["geometry"]["coordinates"][0])
        color = good if delta > 0 else bad
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), color)
        left = key not in "RM"
        tx = 58 if left else 562
        anchor = "lm" if left else "rm"
        label(tx, y - 12, names[key], 17, ink, True, anchor)
        label(tx, y + 13, f"{delta:+.2f} s", 19, color, True, anchor)
        draw.line((tx + 142 if left else tx - 88, y, x - 12 if left else x + 12, y), color, 2)
    label(643, 158, "Average time saved per requested trip", 23, ink, True)
    label(643, 191, "Four paired runs per load   •   95% t intervals", 17, muted)
    rows = list(csv.DictReader((folder / "summary.csv").open()))
    axis = lambda x: 939 + x * 360
    draw.line((axis(0), 242, axis(0), 490), "#93a7b2", 2)
    for i, r in enumerate(row for row in rows if row["metric"] == "seconds"):
        y = 277 + 87 * i
        lo, mid, hi = [float(r[k]) for k in ("lower", "difference", "upper")]
        label(646, y, r["load"] + "%", 20, ink, True)
        draw.line((axis(lo), y, axis(hi), y), muted, 3)
        for a in (lo, hi):
            draw.line((axis(a), y - 8, axis(a), y + 8), muted, 2)
        x = axis(mid)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), good if mid > 0 else bad)
        label(1192, y, f"{mid:+.2f} s", 18, ink, True, "rm")
    for t in (-0.5, 0, 0.5):
        label(axis(t), 509, str(t), 16, muted, False, "mm")
    label(743, 550, "←  slower", 18, bad, True)
    label(1132, 550, "faster  →", 18, good, True, "rm")
    draw.line((643, 585, 1190, 585), "#d3dfe5", 2)
    label(643, 620, "At 100% demand, side-street trips took 0.33 s", 20, ink, True)
    label(643, 652, "longer on average. All three intervals include zero.", 19)
    label(
        36,
        748,
        "Road geometry © OpenStreetMap contributors   •   1 Jan 2025 snapshot   •   SUMO 1.29.0   •   Simulated effects only",
        16,
        muted,
    )
    img.save(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    render(args.folder, args.target)
