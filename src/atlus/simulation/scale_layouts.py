"""Geometric scale siblings. No demand, netconvert, training or scores."""

from dataclasses import replace
import json
import numpy as np

from .designs_v2 import materialize, validate_geometry
from .geometry import table
from .graph_v2 import Frame, compile_graph
from .layout_networks_v2 import INPUT, layouts
from .plan_inbound_v2 import REPORT

FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)


def resize(drawing, factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Scale must be finite and positive")

    def point(p):
        return tuple(float(x) * factor for x in p)

    return replace(
        drawing,
        links=tuple(replace(link, points=tuple(map(point, link.points))) for link in drawing.links),
        nodes=tuple((k, point(p)) for k, p in drawing.nodes),
    )


def main():
    out = []
    for row in layouts():
        if row["role"] != "development" or row["edit"] != "parent":
            continue
        name = row["parent"]
        record = json.loads((INPUT / (name + ".json")).read_bytes())
        original = materialize(record, "parent")
        parent = compile_graph(original)
        if parent.digest != row["graph"]:
            raise ValueError("Wrong geometry")
        for factor in FACTORS:
            frame = Frame(half_m=5000 * factor)
            g = compile_graph(resize(original, factor), frame)
            # Millimetre rounding can permute lexicographic indices. Match in metres.
            from scipy.spatial import cKDTree

            dist, match = cKDTree(np.asarray(parent.nodes) * factor).query(g.nodes)
            if (
                len(g.nodes) != len(parent.nodes)
                or len(g.roads) != len(parent.roads)
                or len(set(match)) != len(parent.nodes)
                or max(dist) > 0.001
                or sorted((match[a.u], match[a.v]) for a in g.arcs)
                != sorted((a.u, a.v) for a in parent.arcs)
            ):
                raise ValueError("Topology changed during scaling " + name)
            lengths = np.array([r.length for r in g.roads])
            expected = {(a.u, a.v): a.length * factor for a in parent.arcs}
            np.testing.assert_allclose(
                [a.length for a in g.arcs],
                [expected[match[a.u], match[a.v]] for a in g.arcs],
                atol=0.002,
                rtol=0,
            )
            try:
                validate_geometry([r.points for r in g.roads])
                result = "pass"
            except ValueError as exc:
                result = str(exc)
            out.append(
                dict(
                    parent=name,
                    family=row["family"],
                    factor=factor,
                    width_km=frame.half_m / 500,
                    graph=g.digest,
                    nodes=len(g.nodes),
                    roads=len(g.roads),
                    arcs=len(g.arcs),
                    shortest_m=min(lengths),
                    road_km=sum(lengths) / 1000,
                    below_30m=int((lengths < 30).sum()),
                    geometry_check=result,
                )
            )
    if len(out) != 240 or len({r["graph"] for r in out}) != 240:
        raise ValueError("Missing or duplicate design")
    table(REPORT / "scale_layouts.csv", out)


if __name__ == "__main__":
    main()
