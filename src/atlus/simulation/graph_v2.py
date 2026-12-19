"""Canonical metric road graph. A polyline crossing never creates a junction."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from math import cos, isfinite, radians, sin
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely as sh


@dataclass(frozen=True)
class Frame:
    center: tuple = (0., 0.)
    angle_deg: float = 0.
    half_m: float = 5000.


@dataclass(frozen=True)
class Link:
    """One directed arc. Reverse the points and endpoints for a second direction."""
    u: str
    v: str
    points: tuple
    access: bool = True
    level: int = 0


@dataclass(frozen=True)
class Drawing:
    links: tuple
    # Extra junctions include isolated nodes. Explicitly protect real degree-two nodes.
    nodes: tuple = ()  # (id, xy)
    protected: tuple = ()
    # Pairs of directed input link indices permanently forbidden at this junction.
    forbidden: tuple = ()


@dataclass(frozen=True)
class Road:
    u: int
    v: int
    points: tuple
    access: bool
    level: int
    length: float
    arcs: tuple


@dataclass(frozen=True)
class Arc:
    u: int
    v: int
    road: int
    reverse: bool
    length: float


@dataclass(frozen=True)
class Graph:
    frame: Frame
    nodes: tuple
    roads: tuple
    arcs: tuple
    outgoing: tuple
    incoming: tuple
    movements: tuple
    digest: str

    def position(self, arc, offset):
        a = self.arcs[arc]
        return a.length - offset if a.reverse else offset


def _simplify(points):
    # Exact in integer millimetres. Preserve backtracks and non-collinear bends.
    out = []
    for p in points:
        if out and p == out[-1]:
            continue
        while len(out) >= 2:
            a, b = out[-2:]
            x, y = b[0]-a[0], b[1]-a[1]
            h, k = p[0]-b[0], p[1]-b[1]
            if x*k != h*y or x*h+y*k <= 0:
                break
            out.pop()
        out.append(p)
    return tuple(out)


def _straight(points):
    """Drop redundant shape samples before quantization can introduce a bend.

    Points are local metres. Allow 0.1 nanometre of perpendicular roundoff.
    Never collapse a reversal.
    """
    out = []
    for p in points:
        if out and p == out[-1]:
            continue
        while len(out)>=2:
            a,b = out[-2:]
            x,y = b[0]-a[0],b[1]-a[1]
            h,k = p[0]-b[0],p[1]-b[1]
            if x*h+y*k<=0 or (x*k-h*y)**2 > 1e-20*((x+h)**2+(y+k)**2):
                break
            out.pop()
        out.append(p)
    return out


def _merge(segments, protected, original):
    """Contract through-only chains, retaining endpoints of ambiguous cycles."""
    incident = defaultdict(set)
    for key in segments:
        for p in (key[0][0], key[0][-1]):
            incident[p].add(key)

    def facing(key, start):
        shape, level = key
        access, directions = segments[key]
        if shape[0] != start:
            return shape[::-1], level, access, {not d for d in directions}
        return shape, level, access, directions

    # Mark chains reachable from a junction. In a closed degree-two component
    # keep bends as seams, so inserting a straight subdivision cannot move them.
    reached = {n for n in incident if len(incident[n]) != 2 or n in protected}
    pending = list(reached)
    while pending:
        n = pending.pop()
        for shape, _ in incident[n]:
            for end in (shape[0],shape[-1]):
                if end not in reached:
                    reached.add(end)
                    pending.append(end)
    for p in sorted(incident):
        if len(incident[p]) != 2 or p in protected:
            continue
        left, right = sorted(incident[p])
        a, level, access, dirs = facing(left, p)
        b, lvl, ok, other = facing(right, p)
        if level != lvl or access != ok or {not d for d in dirs} != other or a[-1] == b[-1]:
            continue
        # A degree-two junction can be an inserted point on a diagonal.
        triple = (a[1],p,b[1])
        straight = len(_straight([original[q] for q in triple]))==2
        if p not in reached and not straight and len(_simplify(triple)) == 3:
            continue
        merged = _simplify((a[:0:-1] if straight else a[::-1])+b[1:])
        rev = merged[0] > merged[-1]
        new = (merged[::-1] if rev else merged, level)
        if new in segments:
            continue
        for old in (left, right):
            for end in (old[0][0], old[0][-1]):
                incident[end].remove(old)
            del segments[old]
        for end in (merged[0], merged[-1]):
            incident[end].add(new)
        segments[new] = (access, {d != rev for d in other})


def compile_graph(drawing, frame=Frame()):
    """Transform coordinates to local metres. Direction flag True means reversed."""
    if not isfinite(frame.half_m) or frame.half_m <= 0 or not isfinite(frame.angle_deg):
        raise ValueError('Invalid metric frame')
    center = np.asarray(frame.center, float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('Invalid frame center')
    t = radians(frame.angle_deg)
    axes = np.array([[cos(t), -sin(t)], [sin(t), cos(t)]])

    original = {}

    def local(points):
        xy = np.asarray(points, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError('Expected finite metric coordinate pairs')
        raw = _straight(tuple(map(tuple, ((xy-center) @ axes).tolist())))
        # Stabilize half-mm ties after applying an inverse rigid transform.
        mm = np.rint(np.round(np.asarray(raw)*1000,6)).astype(np.int64)
        quantized = tuple(map(tuple,mm.tolist()))
        for q,r in zip(quantized,raw):
            original[q] = min(original.get(q,r),r)
        return quantized

    ids, positions = {}, {}

    def register(name, p):
        if ids.setdefault(name, p) != p:
            raise ValueError('Inconsistent junction coordinates')
        if positions.setdefault(p, name) != name:
            raise ValueError('Ambiguous coincident junctions')

    for name, xy in drawing.nodes:
        register(name, local([xy])[0])
    segments, source = {}, []
    for link in drawing.links:
        shape = _simplify(local(link.points))
        if len(shape) < 2 or shape[0] == shape[-1] or link.u == link.v:
            raise ValueError('Zero length or unsplit self-loop')
        if type(link.access) is not bool or type(link.level) is not int:
            raise ValueError('Invalid access or grade')
        register(link.u, shape[0])
        register(link.v, shape[-1])
        rev = shape[0] > shape[-1]
        key = (shape[::-1] if rev else shape, link.level)
        access, directions = segments.setdefault(key, (link.access, set()))
        if access != link.access:
            raise ValueError('Conflicting access on one physical segment')
        directions.add(rev)
        source.append((key, rev))

    if not segments:
        raise ValueError('No roads')
    protected = {ids[name] for name in drawing.protected}
    isolated = set(positions) - {p for shape, _ in segments for p in (shape[0], shape[-1])}
    for i, j in drawing.forbidden:
        if not (0 <= i < len(source) and 0 <= j < len(source)) or drawing.links[i].v != drawing.links[j].u:
            raise ValueError('Invalid structural movement')
        for idx in (i, j):
            shape = source[idx][0][0]
            protected.update((shape[0], shape[-1]))
    _merge(segments, protected, original)
    coords = sorted(isolated | {p for shape, _ in segments for p in (shape[0], shape[-1])})
    index = {p:i for i,p in enumerate(coords)}
    nodes = tuple((x/1000, y/1000) for x,y in coords)
    roads, arcs, arc_id = [], [], {}
    outgoing, incoming = [[] for _ in nodes], [[] for _ in nodes]
    for key, (access, directions) in sorted(segments.items()):
        shape, level = key
        u, v = index[shape[0]], index[shape[-1]]
        points = tuple((x/1000,y/1000) for x,y in shape)
        length = sh.LineString(points).length
        indices = []
        for rev in sorted(directions):
            a,b = (v,u) if rev else (u,v)
            i = len(arcs)
            indices.append(i)
            outgoing[a].append(i)
            incoming[b].append(i)
            arc_id[key,rev] = i
            arcs.append(Arc(a,b,len(roads),rev,length))
        roads.append(Road(u,v,points,access,level,length,tuple(indices)))
    banned = {(arc_id[source[i]],arc_id[source[j]]) for i,j in drawing.forbidden}
    movements = tuple((i,j) for i,a in enumerate(arcs) for j in outgoing[a.v] if (i,j) not in banned)
    identity = ['metric-v2',float(frame.half_m),coords,
                [(k,a,sorted(d)) for k,(a,d) in sorted(segments.items())],sorted(banned)]
    digest = hashlib.sha256(json.dumps(identity,separators=(',',':')).encode()).hexdigest()
    return Graph(frame,nodes,tuple(roads),tuple(arcs),tuple(map(tuple,outgoing)),
                 tuple(map(tuple,incoming)),movements,digest)


def catalog_drawing(row):
    """Same projection and availability as v1, without building all-pairs distances."""
    raw = (Path('dataset')/row['graph_path']).read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(raw).hexdigest() != row['graph_sha256']:
        raise ValueError('Changed graph source')
    root = ET.fromstring(raw)
    keys = {k.get('id'):k.get('attr.name') for k in root.findall('{*}key')}

    def attrs(e):
        return {keys[d.get('key')]:d.text for d in e.findall('{*}data')}

    g = root.find('{*}graph')
    meta = attrs(g)
    center = np.array([float(meta['crop_centre_lon']), float(meta['crop_centre_lat'])])
    scale = [111320*cos(radians(center[1])),111320]
    nodes = {}
    for n in g.findall('{*}node'):
        a = attrs(n)
        nodes[n.get('id')] = np.array([float(a['x']),float(a['y'])])
    links = []
    for e in g.findall('{*}edge'):
        a = attrs(e)
        u,v = e.get('source'),e.get('target')
        if u == v or a.get('access') in ('private','no') or float(a['length']) <= 0:
            continue
        xy = sh.get_coordinates(sh.from_wkt(a['geometry'])) if a.get('geometry') else np.array([nodes[u],nodes[v]])
        if np.linalg.norm(xy[-1]-nodes[u]) < np.linalg.norm(xy[0]-nodes[u]):
            xy = xy[::-1]
        xy[0],xy[-1] = nodes[u],nodes[v]
        bridge = a.get('bridge','no') not in ('no','false')
        access = 'motorway' not in a.get('highway','') and not bridge
        # Freeze the source projection on the original metric-v2 millimetre
        # grid once, before any new editor coordinates or frame transforms.
        metric = np.rint((xy-center)*scale*1000)/1000
        links.append(Link(u,v,metric,access,int(bridge)))
    return Drawing(tuple(links)), tuple(center)


def from_catalog(row):
    drawing,_ = catalog_drawing(row)
    return compile_graph(drawing)
