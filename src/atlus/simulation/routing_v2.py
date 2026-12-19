"""Shortest legal journeys on a directed line graph with partial endpoints."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .graph_v2 import Graph


@dataclass(frozen=True)
class Position:
    road: int
    offset: float  # metres measured along the canonical physical polyline


@dataclass(frozen=True)
class Trip:
    start: Position
    end: Position
    direct: float
    depart: int


@dataclass(frozen=True)
class Bank:
    graph_hash: str
    trips: tuple


@dataclass(frozen=True)
class Route:
    arcs: tuple
    depart_m: float
    arrival_m: float
    metres: float


@dataclass(frozen=True)
class RouteLedger:
    graph_hash: str
    routes: tuple  # one Route or None for every request


def options(g, pos, start):
    if not 0 <= pos.road < len(g.roads):
        raise ValueError('Unknown endpoint road')
    road = g.roads[pos.road]
    if not road.access or not 0 <= pos.offset <= road.length:
        raise ValueError('Invalid endpoint position')
    if pos.offset == 0 or pos.offset == road.length:
        # Exactly at a junction there is no prior/next movement constraint.
        node = road.u if pos.offset == 0 else road.v
        if start:
            return [(i,0.) for i in g.outgoing[node]]
        return [(i,g.arcs[i].length) for i in g.incoming[node]]
    return [(i,g.position(i,pos.offset)) for i in road.arcs]


def assign(graph: Graph, movement_mask, bank: Bank) -> RouteLedger:
    """Batch at most 32 reverse searches. Break ties by canonical arc sequence."""
    if graph.digest != bank.graph_hash:
        raise ValueError('Bank belongs to a different graph')
    mask = tuple(movement_mask)
    if len(mask) != len(graph.movements) or any(type(x) is not bool for x in mask):
        raise ValueError('Expected a boolean per structural movement')
    arcs = graph.arcs
    successors = [[] for _ in arcs]
    src, dst, cost = [], [], []
    for (a,b),keep in zip(graph.movements,mask):
        if keep:
            successors[a].append(b)
            src.append(a)
            dst.append(b)
            cost.append(arcs[a].length)
    # Reverse distance from target to i includes the full length of i and
    # excludes target. The first and final partial segments are added separately.
    reverse = csr_matrix((cost,(dst,src)),shape=(len(arcs),len(arcs)))
    requests = defaultdict(list)
    best = [None]*len(bank.trips)
    for k,trip in enumerate(bank.trips):
        starts = options(graph,trip.start,True)
        for target,y in options(graph,trip.end,False):
            requests[target].append((k,starts,y))

    def consider(k,path,x,y,length):
        old = best[k]
        if old is None or length < old.metres-1e-8 or (
                abs(length-old.metres) <= 1e-8 and path < old.arcs):
            best[k] = Route(path,x,y,length)

    targets = sorted(requests)
    for offset in range(0,len(targets),32):
        chunk = targets[offset:offset+32]
        distances = dijkstra(reverse,indices=chunk,directed=True)
        for target,dist in zip(chunk,distances):
            for k,starts,y in requests[target]:
                for first,x in starts:
                    if first == target and x <= y:
                        consider(k,(first,),x,y,y-x)
                        continue
                    if not successors[first]:
                        continue
                    current = min(successors[first],key=dist.__getitem__)
                    length = float(arcs[first].length-x+dist[current]+y)
                    if not isfinite(length) or (best[k] and length > best[k].metres+1e-8):
                        continue
                    path = [first,current]
                    while current != target:
                        nxt = min(successors[current],key=dist.__getitem__)
                        if dist[nxt] >= dist[current]:
                            raise ValueError('Nondecreasing shortest path')
                        path.append(nxt)
                        current = nxt
                    consider(k,tuple(path),x,y,length)
    return RouteLedger(graph.digest,tuple(best))
