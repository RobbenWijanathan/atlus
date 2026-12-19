"""Deterministic corridor hierarchy, controls and legal turn masks."""
from collections import defaultdict
from dataclasses import dataclass
from math import atan2, degrees, fsum, hypot, ceil
from functools import lru_cache

from .graph_v2 import Graph
from .plan_inbound_v2 import POLICIES


@dataclass(frozen=True)
class Layout:
    corridor: tuple
    major: tuple
    signals: frozenset
    angles: tuple
    restricted: tuple


@dataclass(frozen=True)
class Policy:
    graph_hash: str
    code: str
    layout: Layout
    junctions: tuple
    priorities: tuple
    speeds_kmh: tuple
    movement_mask: tuple
    cycle: int


def _tangent(points):
    """Unit vector from junction to a point ten metres along the physical arm."""
    x,y = points[0]
    remaining = 10.
    for (a,b),(c,d) in zip(points,points[1:]):
        length = hypot(c-a,d-b)
        if length >= remaining:
            c,d = a+(c-a)*remaining/length,b+(d-b)*remaining/length
            break
        remaining -= length
    norm = hypot(c-x,d-y)
    if norm == 0:
        raise ValueError('Ambiguous arm tangent')
    return (c-x)/norm,(d-y)/norm


def _angle(a,b):
    # Incoming tangent is the negative of the first outward arm.
    return degrees(atan2(a[1]*b[0]-a[0]*b[1],-a[0]*b[0]-a[1]*b[1]))


@lru_cache(maxsize=2)
def layout(graph: Graph):
    arms = [dict() for _ in graph.nodes]
    parent = list(range(len(graph.roads)))
    for i,r in enumerate(graph.roads):
        arms[r.u][i] = _tangent(r.points)
        arms[r.v][i] = _tangent(r.points[::-1])

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    through = defaultdict(list)
    for v,junction in enumerate(arms):
        preferred = {}
        for i,a in junction.items():
            angle,j = min(((abs(_angle(a,b)),j) for j,b in junction.items() if i!=j),
                          default=(180,None))
            if angle <= 30:
                preferred[i] = j
        for i,j in preferred.items():
            if i<j and preferred.get(j)==i:
                u,w = find(i),find(j)
                parent[max(u,w)] = min(u,w)
                through[v].append((i,j))

    corridor = tuple(find(i) for i in range(len(parent)))
    lengths = defaultdict(list)
    for i,c in enumerate(corridor):
        lengths[c].append(graph.roads[i].length)
    totals = {k:round(fsum(v),3) for k,v in lengths.items()}
    cutoff = sorted(totals.values(),reverse=True)[ceil(len(totals)/4)-1]
    major = tuple(totals[c]>=cutoff for c in corridor)
    angles,returns,forward = [],[],set()
    allowed = set()
    for i,j in graph.movements:
        a,b = graph.arcs[i],graph.arcs[j]
        angle = _angle(arms[a.v][a.road],arms[a.v][b.road])
        angles.append(angle)
        allowed.add((a.v,a.road,b.road))
        if a.u != b.v:
            forward.add(i)
        returns.append(a.road == b.road or (a.u == b.v and abs(angle)>=150))
    mask = tuple(not (ret and i in forward) for ret,(i,_) in zip(returns,graph.movements))

    signals = set()
    for v,pairs in through.items():
        # Through movements conflict when their arms interleave around the node.
        order = sorted(arms[v],key=lambda i:atan2(*arms[v][i][::-1]))
        rank = {arm:k for k,arm in enumerate(order)}
        usable = [(i,j) for i,j in pairs if major[i] and
                  ((v,i,j) in allowed or (v,j,i) in allowed)]
        for i,j in usable:
            lo,hi = sorted((rank[i],rank[j]))
            if any(corridor[i]!=corridor[k] and
                   ((lo<rank[k]<hi) != (lo<rank[l]<hi)) for k,l in usable):
                signals.add(v)
    return Layout(corridor,major,frozenset(signals),tuple(angles),mask)


def realize(graph: Graph, code: str) -> Policy:
    """TFA and S60 are supplemental stop and short-cycle comparisons."""
    if code not in (*POLICIES,'LFA','TFA','S60'):
        raise ValueError('Unknown infrastructure policy')
    plan = layout(graph)
    major = tuple(plan.major[a.road] for a in graph.arcs)
    priorities = tuple(2 if m and code!='LFA' else 1 for m in major)
    speeds = tuple((50 if m else 30) if code[1]=='H' else 40 for m in major)
    nodes = []
    for v,inc in enumerate(graph.incoming):
        if code=='LFA':
            nodes.append('right_before_left')
        elif code[0]=='S' and v in plan.signals:
            nodes.append('traffic_light')
        elif code=='TFA' and len({priorities[i] for i in inc})==2:
            nodes.append('priority_stop')
        else:
            nodes.append('priority')
    mask = plan.restricted if code[2]=='R' else (True,)*len(graph.movements)
    return Policy(graph.digest,code,plan,tuple(nodes),priorities,speeds,mask,60 if code=='S60' else 90)
