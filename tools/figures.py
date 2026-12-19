"""Vector plots for the recorded inbound and multiscale experiments."""

from html import escape

INK, BLUE, RED = "#19334b", "#006e77", "#af4124"


class Plot:
    def __init__(self, height, title, subtitle):
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 {height}" '
            f'font-family="Arial,sans-serif" fill="{INK}">',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(subtitle)}</desc>",
            '<rect width="100%" height="100%" fill="#fff"/>',
        ]
        self.text(24, 34, title, 23)
        self.text(24, 61, subtitle, 15)

    def text(self, x, y, label, size=15, color=INK, align="start"):
        self.elements.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                             f'text-anchor="{align}">{escape(str(label))}</text>')

    def line(self, x, y, end, bottom, color="#cddae0", width=1):
        self.elements.append(f'<path d="M{x:.2f} {y} L{end:.2f} {bottom}" '
                             f'stroke="{color}" stroke-width="{width}"/>')

    def dot(self, x, y, color, radius=5):
        self.elements.append(f'<circle cx="{x:.2f}" cy="{y}" r="{radius}" fill="{color}"/>')

    def finish(self):
        return "\n".join(self.elements + ["</svg>", ""])


def repeated(pairs):
    p = Plot(318, "Service at two inbound workloads",
             "51 maps ordered by service at 1,000 requests. Each point averages ten runs on the same map.")
    for value in range(0, 101, 20):
        y = 266 - value * 1.8
        p.line(58, y, 816, y)
        p.text(48, y + 5, value, 13, align="end")
    for i, (low, high) in enumerate(pairs):
        x = 70 + i * 14.7
        a, b = round(266 - low * 1.8, 2), round(266 - high * 1.8, 2)
        p.line(x, a, x, b, "#a9bfcc", 2)
        p.dot(x, a, BLUE, 4)
        p.dot(x, b, RED, 4)
    p.text(58, 298, "Service points")
    p.text(280, 298, "●  1,000 requests", color=BLUE)
    p.text(510, 298, "●  4,000 requests", color=RED)
    return p.finish()


def comparison(transfer, city):
    p = Plot(552, "Performance depends on source and workload",
             "Mean absolute error in service points. Lower is better. The right panel uses four whole footprints.")
    p.text(296, 98, "C1 development", 17)
    p.text(561, 98, "Whole footprints", 17)
    for x, label in zip([26, 171, 310, 392, 477, 584, 670, 763],
                        ["Model", "Trained on", "Real", "Synthetic", "50/50", "Low", "High", "Mean"]):
        p.text(x, 126, label, 14, align="start" if x < 300 else "middle")
    lookup = {r[0]: r[1:4] for r in city}
    rows = [r[3:5] + [r[6]] + lookup[f"{r[0]} ({r[1]})"] for r in transfer]
    minima = [min(map(float, col)) for col in zip(*rows)]
    for i, (source, values) in enumerate(zip(transfer, rows)):
        y = 153 + 31 * i
        if i % 3 == 0:
            p.line(24, y - 20, 810, y - 20)
            p.text(26, y, source[0])
        p.text(171, y, source[1])
        for j, (x, value) in enumerate(zip([310, 392, 477, 584, 670, 763], values)):
            best = float(value) == minima[j]
            if best:
                p.elements.append(f'<rect x="{x-34}" y="{y-17}" width="68" height="23" fill="{BLUE}"/>')
            p.text(x, y, value, 16, "#fff" if best else INK, "middle")
    p.text(24, 532, "Shading marks the smallest observed error in each column. Differences may reflect sampling variation.", 14)
    return p.finish()


def effects(rows):
    p = Plot(320, "Closing a road under heavy demand",
             "Change in service points after closure. Positive values indicate improvement. Each row is one city.")
    scale = lambda value: 400 + 14 * float(value)
    for tick in range(-15, 26, 5):
        x = scale(tick)
        p.line(x, 95, x, 269, INK if tick == 0 else "#dee6ea")
        p.text(x, 87, tick, 13, align="middle")
    for i, (name, a, b, avg, ann, _) in enumerate(rows):
        y = 124 + 58 * i
        p.text(24, y + 5, name, 17)
        p.line(scale(a), y - 7, scale(b), y - 7, BLUE, 2)
        for value in a, b:
            p.dot(scale(value), y - 7, BLUE)
        p.dot(scale(ann), y + 9, RED)
        p.text(805, y + 5, f"{float(avg):+.2f}", 15, BLUE, "end")
    p.text(805, 87, "Mean", 13, BLUE, "end")
    p.text(24, 299, "●  Two paired SUMO effects and their mean at right", 15, BLUE)
    p.text(474, 299, "●  Numerical ANN trained on real layouts", 15, RED)
    return p.finish()
