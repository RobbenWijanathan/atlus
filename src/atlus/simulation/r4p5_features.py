"""Drawing-only encoder. No demand samples, assignment, simulator or centrality."""

import numpy as np
from . import r4b_features as old


def features(g, c, km, pattern="inbound", radius=500, rate=2000):
    width = km * 1000
    xy = np.asarray(g.nodes) / width
    u, v = np.array([(a.u, a.v) for a in g.arcs]).T
    allowed = np.asarray(c["mask"])
    moves = np.asarray(g.movements)
    if (
        allowed.dtype != bool
        or len(allowed) != len(moves)
        or g.frame.half_m != width / 2
        or not allowed.any()
        or pattern not in old.PATTERNS
        or rate <= 0
    ):
        raise ValueError("Unsupported geometry or scenario")
    src, dst = moves[allowed].T
    if not np.array_equal(v[src], u[dst]):
        raise ValueError("Disconnected movement")
    lines = [np.asarray(g.roads[a.road].points)[:: -1 if a.reverse else 1] for a in g.arcs]
    first = np.array([p[1] - p[0] for p in lines])
    last = np.array([p[-1] - p[-2] for p in lines])
    bearing = np.arctan2(*first.T[::-1])
    angle = bearing[dst] - np.arctan2(*last[src].T[::-1])
    junction = np.asarray(c["junctions"])
    priority = np.asarray(c["priorities"])
    rad = c.get("node_radius_m") or 0

    def count(idx):
        return np.bincount(idx, minlength=len(xy))

    node = np.column_stack(
        [
            np.ones(len(xy)),
            junction == "traffic_light",
            junction == "priority_stop",
            count(v[src]),
            count(v[moves[~allowed, 0]]),
            np.zeros((len(xy), 2)),
            np.full(len(xy), rad),
            np.full(len(xy), "node_radius_m" in c),
            count(v),
            count(u),
        ]
    )
    arc = np.column_stack(
        [
            [a.length for a in g.arcs],
            [len(g.roads[a.road].arcs) == 1 for a in g.arcs],
            c["speeds"],
            priority,
            [g.roads[a.road].access for a in g.arcs],
            np.cos(bearing),
            np.sin(bearing),
            xy[u],
            xy[v],
            node[u, 9:11],
            node[v, 9:11],
            node[v, 1:5],
            node[v, 7:9],
            [g.roads[a.road].level for a in g.arcs],
        ]
    )
    edge = np.column_stack(
        [
            np.sin(angle),
            np.cos(angle),
            u[src] == v[dst],
            priority[dst] - priority[src],
            node[v[src], 1:3],
        ]
    )
    context = np.r_[
        km, radius, np.log1p(rate), rate / km**2, c["cycle"] or 0, np.array(old.PATTERNS) == pattern
    ]
    table = np.r_[
        len(xy) / km**2,
        arc[:, 0].sum() / km**2,
        old.summary(arc[:, :5])[:-1],
        old.summary(node[:, [1, 2, 3, 4, 7, 8, 9, 10]])[:-1],
        old.summary(edge)[:-1],
        context,
    ]
    # The existing geometric pixel splitter accepts placeholder traffic columns.
    raster = old.render(lines, np.c_[arc, np.zeros(len(u))], node, xy, np.empty((0, 2, 2)), width)
    image = raster["image"][:, np.r_[0:8, 16:26, 30:32]]
    if table.shape != (144,) or arc.shape[1] != 22 or edge.shape[1] != 6 or image.shape[1] != 20:
        raise ValueError("Feature schema")
    return dict(
        table=table,
        arc=arc,
        src=src,
        dst=dst,
        edge=edge,
        image=image,
        **{k: raster[k] for k in ("pixel", "region", "road", "length")},
    )


def verify(a, b):
    # Independently compiled channels must agree with structural portions of R4.
    np.testing.assert_allclose(a["arc"], b["arc"][:, np.r_[0:5, 6:23]], atol=2e-5, rtol=2e-6)
    np.testing.assert_allclose(a["edge"], b["edge"][:, :6], atol=2e-5, rtol=2e-6)
    np.testing.assert_allclose(a["table"][-9:], b["common"][-9:])
    keep = b["image"][:, 16] > 0
    # Junction-only pixels can include the final endpoint of an incoming segment.
    image = b["image"][:, np.r_[0:8, 16:26, 30:32]]
    used = image.any(1)
    np.testing.assert_array_equal(a["pixel"], b["pixel"][used])
    np.testing.assert_allclose(a["image"], image[used], atol=2e-5, rtol=2e-6)
