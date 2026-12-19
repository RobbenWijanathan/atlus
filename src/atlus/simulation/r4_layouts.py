"""Parameterized drawings in metres. A vertex is a design point, not necessarily a junction."""
from dataclasses import asdict, dataclass
from itertools import product
from math import ceil, cos, sin, tau, isfinite
from random import Random
import networkx as nx
import numpy as np

from .designs_v2 import validate_geometry
from .geometry import table
from .graph_v2 import Drawing, Frame, Link, compile_graph
from .plan_inbound_v2 import POLICIES, REPORT, read
from .policy_v2 import realize

FAMILIES = ('grid','organic','hierarchy','mixed','radial')
WIDTHS = (2.5,5,10,20,40)
SIDES = (5,10,20,40,80)


@dataclass(frozen=True)
class Design:
    family: str
    side: int
    km: float
    seed: int = 41
    redundancy: float = 1.
    crossings: int | None = None
    one_way: float = 0.


def generate(d):
    """Join two internally connected regions with exactly k physical links.

    Redundancy controls the fraction of optional intra-region links retained.
    One-way fraction refers to all retained links, subject to backbone feasibility.
    """
    n = d.side
    if (d.family not in FAMILIES or not isinstance(n,int) or n<3 or
            not isfinite(d.km) or d.km<=0 or not 0<=d.redundancy<=1 or
            not 0<=d.one_way<=1):
        raise ValueError('Invalid design')
    k = n if d.crossings is None else d.crossings
    if not isinstance(k,int) or not 1<=k<=n:
        raise ValueError('Invalid crossing count')
    rng = Random(d.seed)
    radius = 475*d.km
    spacing = 2*radius/(n-1)
    radial = d.family=='radial'
    xy,inside,cut = {},[],[]
    # The cut separates rings or the left and right halves of the grid.
    for i,j in product(range(n),repeat=2):
        v = i*n+j
        x,y = i*spacing-radius,j*spacing-radius
        if radial:
            r = radius*(.2+.8*i/(n-1))
            x,y = r*cos(tau*j/n),r*sin(tau*j/n)
        elif d.family=='organic' or (d.family=='mixed' and i>=n//2):
            x += rng.uniform(-.17,.17)*spacing
            y += rng.uniform(-.17,.17)*spacing
        xy[v] = (x,y)
        if j or radial:
            inside.append((v,i*n+(j-1)%n))
        if i:
            (cut if i==n//2 else inside).append((v,v-n))
    if not radial:
        # Keep extrema inside the frame even for the smallest lattices.
        for axis in (0,1):
            scale = radius/max(abs(p[axis]) for p in xy.values())
            xy = {i: (x*scale,y) if axis==0 else (x,y*scale) for i,(x,y) in xy.items()}
    rng = Random(f'{d.seed}:backbone')
    rng.shuffle(inside)
    if d.family=='hierarchy':
        # Connect each row along its full length, joining rows at a central spine.
        inside.sort(key=lambda e: 0 if e[0]-e[1]==1 else 1 if e[0]%n==n//2 else 2)
    components = nx.utils.UnionFind(xy)
    fixed,extra = [],[]
    for a,b in inside:
        if components[a]!=components[b]:
            components.union(a,b)
            fixed.append((a,b))
        else:
            extra.append((a,b))
    rng.shuffle(cut)
    fixed.append(cut[0])
    rng.shuffle(extra)
    optional = cut[1:k]+extra[:round(len(extra)*d.redundancy)]
    rng.shuffle(optional)
    count = round(d.one_way*(len(fixed)+len(optional)))
    edges = optional+fixed
    if count>len(optional):
        # DFS tree edges go out, non-tree edges return to ancestors.
        # This strongly orients each bridgeless block. Keep bridges two-way.
        h = nx.Graph(edges)
        tree = set(nx.dfs_edges(h,source=0))
        order = {v:i for i,v in enumerate(nx.dfs_preorder_nodes(h,source=0))}
        bridges = {frozenset(e) for e in nx.bridges(h)}
        edges.sort(key=lambda e:frozenset(e) in bridges)
        if count>len(edges)-len(bridges):
            raise ValueError('Insufficient redundant links for requested one-way fraction')
        for i,(a,b) in enumerate(edges[:count]):
            u,v = sorted((a,b),key=order.get)
            edges[i] = (u,v) if (u,v) in tree else (v,u)
    links = []
    for idx,(a,b) in enumerate(edges):
        if count<=len(optional) and idx<count and rng.getrandbits(1):
            a,b = b,a
        points = (xy[a],xy[b])
        if radial and a//n==b//n:
            # Ring segments follow arcs. A polygon corner at every junction
            # otherwise forces SUMO to brake on a nominally straight movement.
            steps = ceil(90/n)
            r = radius*(.2+.8*(a//n)/(n-1))
            sign = 1 if (b-a)%n==1 else -1
            angles = (tau*(a%n+sign*t/steps)/n for t in range(1,steps))
            points = (xy[a],*((r*cos(t),r*sin(t)) for t in angles),xy[b])
        links.append(Link(str(a),str(b),points))
        if idx>=count:
            links.append(Link(str(b),str(a),points[::-1]))
    return Drawing(tuple(links),protected=tuple(map(str,xy)))


def build(d):
    g = compile_graph(generate(d),Frame(half_m=d.km*500))
    validate_geometry([r.points for r in g.roads])
    graph = nx.DiGraph((a.u,a.v) for a in g.arcs)
    if len(graph)!=d.side**2 or not nx.is_strongly_connected(graph):
        raise ValueError('Disconnected layout')
    return g


def panel():
    # Scale series first, then matched one-factor changes at 10 km.
    for family,n,km in product(FAMILIES,SIDES,WIDTHS):
        # Hierarchy disappears in a fully connected grid.
        base = .35 if family=='hierarchy' else 1.
        yield Design(family,n,km,redundancy=base)
        if km==10:
            for k in (1,3):
                yield Design(family,n,km,redundancy=base,crossings=k)
            yield Design(family,n,km,redundancy=base,one_way=.15)
            yield Design(family,n,km,redundancy=.15 if family=='hierarchy' else .6)


def measure(d):
    values = dict(graph='',nodes='',junctions='',roads='',arcs='',cycles='',bridges='',
                  shortest_m='',road_km='',one_way_share='',degree='',signals='',policies='')
    row = dict(**asdict(d),role='held_family' if d.family=='mixed' else 'development',
               group=f'{d.family}-{d.side}-{d.seed}',status='ok',**values)
    try:
        g = build(d)
    except ValueError as exc:
        if str(exc) not in ('short or self-crossing road','acute junction',
                            'Insufficient redundant links for requested one-way fraction'):
            raise
        row['status'] = str(exc)
        return row
    h = nx.Graph((r.u,r.v) for r in g.roads)
    roads = len(g.roads)
    policies = [realize(g,key) for key in POLICIES]
    row.update(graph=g.digest,nodes=len(h),junctions=sum(x>=3 for _,x in h.degree),
               roads=roads,arcs=len(g.arcs),cycles=roads-len(h)+1,bridges=sum(1 for _ in nx.bridges(h)),
               shortest_m=min(r.length for r in g.roads),road_km=sum(r.length for r in g.roads)/1000,
               one_way_share=2-len(g.arcs)/roads,degree=2*roads/len(h),
               signals=len(policies[0].layout.signals),policies=len(policies))
    return row


def transfer_panel():
    # Development diagnostics only. Preserve the mixed family for later outcomes.
    for family,seed in product(('grid','organic','hierarchy','radial'),(51,52,53)):
        yield Design(family,54,20,seed,redundancy=.54,one_way=.85)


def main():
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(measure,[*transfer_panel(),*panel()]))
    for r in rows:
        r['series'] = 'controlled' if r['seed']==41 else 'transfer_probe'
    valid = [r for r in rows if r['graph']]
    if len(set(r['graph'] for r in valid))!=len(valid):
        raise ValueError('Duplicate geometries')
    table(REPORT/'r4_layouts.csv',rows)
    real = [r for r in read(REPORT/'scale_audit.csv') if r['role']=='development']
    comparisons = []
    for name,fn in [('nodes',lambda r:float(r['nodes'])),
                    ('mean_degree',lambda r:2*float(r['roads'])/float(r['nodes'])),
                    ('one_way_share',lambda r:2-float(r['arcs'])/float(r['roads'])),
                    ('mean_length_m',lambda r:1000*float(r['road_km'])/float(r['roads']))]:
        lo,med,hi = np.quantile([fn(r) for r in real],[.05,.5,.95])
        for family,series in product(FAMILIES,('controlled','transfer_probe')):
            vals = [fn(r) for r in valid if r['family']==family and r['km']==20 and r['series']==series]
            if not vals:
                continue
            comparisons.append(dict(feature=name,family=family,series=series,real_n=len(real),real_p05=lo,
                         real_median=med,real_p95=hi,generated_n=len(vals),median=np.median(vals),
                         inside=sum(lo<=v<=hi for v in vals)))
    table(REPORT/'r4_structure.csv',comparisons)
    print(Counter(r['status'] for r in rows))


if __name__=='__main__':
    main()
