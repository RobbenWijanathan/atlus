"""One continuous street network, from trunk routes to neighborhood infill."""
from math import hypot, sin, cos, pi
import networkx as nx
import numpy as np
import shapely as sh
from atlus.simulation.graph_v2 import Drawing, Link, Frame, compile_graph
from atlus.simulation.r4_demand import Domain
from atlus.simulation.c1_plan import seed, DENSITY
from spatial import orient

LIMITS = dict(centers=(1, 5), bridges=(1, 5), density=(1, 3), rings=(0, 3),
              connectivity=(0, 100), direction=(0, 60), seed=(0, 999999))


def scenario(spec):
    d = {k: spec[k] for k in (*LIMITS, 'terrain', 'streets')}
    for k, (lo, hi) in LIMITS.items():
        if type(d[k]) != int or not lo <= d[k] <= hi:
            raise ValueError(k)
    km = spec['km']
    if type(km) not in (int, float) or km not in (1, 2.5, 4, 5):
        raise ValueError('km')
    if d['terrain'] not in ('River', 'Coast', 'Inland') or d['streets'] not in ('Mixed', 'Grid', 'Winding', 'Radial'):
        raise ValueError('layout')
    return dict(kind='city', km=km, design=d, area=km**2,
                seeds=[seed(f"city/{d['seed']}/{i}") for i in range(2)],
                loads=[round(50*km)*m for m in DENSITY])


def edge(a, b):
    return tuple(sorted((a, b)))


def network(row):
    d = row['design']
    # Independent streams keep the land, street alignment and hubs fixed when
    # changing connectivity, crossing count or one-way access.
    land, sites, growth, traffic = [np.random.default_rng(s) for s in np.random.SeedSequence(d['seed']).spawn(4)]
    h = row['km']*500
    n = (12, 16, 20)[d['density']-1]
    river = d['terrain'] == 'River'
    coast = d['terrain'] == 'Coast'
    style = d['streets']
    split = n//2 + int(land.integers(-2, 2))
    phase, twist, angle = land.uniform(0, 2*pi, 3)
    rotate = int(land.integers(4))
    bend = dict(Grid=.08, Mixed=.55, Winding=1., Radial=.36)[style]
    # Keep room for blocks, avoid forcing subcenters into the four corners.
    candidates = [(i,j) for i in range(2,n-1) for j in range(2,n-1)
                  if (not river or abs(i-split-.5)>1.5)
                  and hypot(i-n/2,j-n/2)<n*.48]
    hubs = []
    for k in range(d['centers']):
        pool = [p for p in candidates if p not in hubs]
        def merit(p):
            x,y = p
            if not hubs:
                return -hypot(x-n/2,y-n/2) + sites.uniform(0,n*.36)
            distance = min(hypot(x-i,y-j) for i,j in hubs)
            return min(n*.38,distance) + sites.uniform(0,n*.26)
        hubs.append(max(pool, key=merit))
    reach = [min(x,n-x,y,n-y,abs(x-split-.5)-.5 if river else n,
                 *(max(abs(x-i),abs(y-j))*.5 for i,j in hubs if (x,y)!=(i,j)))
             for x,y in hubs]
    size = sites.uniform(.65,1.2,len(hubs))
    size[0] = 1.12
    radial = [style=='Radial' or (style=='Mixed' and (k==0 or sites.random()<.45))
              for k in range(len(hubs))]

    # Smooth deflections shared by whole streets. The square-to-round change
    # fades to zero at each district edge so adjacent districts still meet.
    # Unequal block widths, continuous even at the river. A mild rotation
    # within the map and taper toward the fringe vary the settlement outline.
    def spacing():
        widths = land.uniform(.64,1.36,n)
        return np.r_[0,2*np.cumsum(widths)/sum(widths)]-1
    sx,sy = spacing(),spacing()
    def axis_at(values,t):
        k = min(int(t),n-1)
        return values[k]+(values[k+1]-values[k])*(t-k)
    turn = land.uniform(-.46,.46) if not river and not coast else 0
    def project(i,j):
        for (x,y),r,rounding in zip(hubs,reach,radial):
            a,b = i-x,j-y
            m = max(abs(a),abs(b))
            if rounding and 0<m<r:
                f = 1-.94*min(1,2*(1-m/r))*(1-m/hypot(a,b))
                i,j = x+a*f,y+b*f
                break
        u,v = axis_at(sx,i),axis_at(sy,j)
        if turn:
            radius = hypot(u,v)
            a = turn*(1-.48*radius)
            u,v = u*cos(a)-v*sin(a),v*cos(a)+u*sin(a)
            u *= 1-.17*v*v
            v *= 1-.17*u*u
        v += bend*(.14*sin(3.7*u+twist)+.055*sin(7*u+angle))*(1-.72*v*v)
        if river:
            mid = axis_at(sx,split+.5)
            u += (.18*sin(3*v+phase)+.04*sin(6*v+twist))*(1-abs(u-mid)/(1+abs(mid)))
        if coast:
            u -= (.33+.19*sin(3.6*v+phase)+.07*sin(7*v+twist))*(u+1)/2
        u += bend*(.115*sin(3*v+angle)+.048*sin(7*v+phase))*(1-.8*u*u)
        for _ in range(rotate):
            u,v = -v,u
        return (float(.91*h*u),float(.91*h*v))

    water = []
    square = sh.box(-h,-h,h,h)
    if river or coast:
        def bank(i):
            pts = [project(i,j/4) for j in range(n*4+1)]
            axis = (rotate+1)%2
            sign = 1 if pts[-1][axis]>0 else -1
            def extend(p,s):
                q = list(p)
                q[axis] = s*h*1.1
                return tuple(q)
            return [extend(pts[0],-sign),*pts,extend(pts[-1],sign)]
        if river:
            outline = bank(split+.22)+bank(split+.78)[::-1]
        else:
            shore = bank(n+.24)
            axis = rotate%2
            def sea(p):
                q = list(p)
                q[axis] = 1.1*h*(1 if rotate<2 else -1)
                return tuple(q)
            outline = [*shore,sea(shore[-1]),sea(shore[0])]
        wet = sh.Polygon(outline).intersection(square)
        water = list(wet.exterior.coords)
        square = square.difference(wet)
    domain = Domain(square, project(*hubs[0]), 'closed')
    row['area'] = domain.km2

    # Complete avenues, diagonals and circuits are reserved before local infill.
    main, circuits, diagonals = set(), set(), {}
    def route(path, group):
        for a,b in zip(path,path[1:]):
            if river and min(a[0],b[0])==split and a[0]!=b[0]:
                continue
            if a[0]!=b[0] and a[1]!=b[1]:
                cell = min(a[0],b[0]),min(a[1],b[1])
                if diagonals.setdefault(cell,edge(a,b))!=edge(a,b):
                    continue
            group.add(edge(a,b))

    for k,(x,y) in enumerate(hubs):
        if k==0 or sites.random()<.5:
            route([(i,y) for i in range(n+1) if k==0 or abs(i-x)<=n*.29],main)
        if k==0 or sites.random()<.5:
            route([(x,j) for j in range(n+1) if k==0 or abs(j-y)<=n*.32],main)
        if radial[k] or (style!='Grid' and sites.random()<.45):
            for slope in ([1,-1] if radial[k] else [1]):
                route([(x+t,y+slope*t) for t in range(-n,n+1)
                       if 0<=x+t<=n and 0<=y+slope*t<=n and abs(t)<=reach[k]+1],main)
        for radius in range(1,min(d['rings'],int(reach[k]))+1):
            for s in (-radius,radius):
                route([(x+s,y+j) for j in range(-radius,radius+1)],circuits)
                route([(x+j,y+s) for j in range(-radius,radius+1)],circuits)
    if river:
        for i in (split,split+1):
            route([(i,j) for j in range(n+1)],main)
    if coast:
        route([(n,j) for j in range(n+1)],main)

    # A seeded development boundary and contiguous runs of side streets.
    grid = nx.Graph()
    reserved = {p for pair in main|circuits for p in pair} | set(hubs)
    def intensity(i,j):
        return max(1-hypot(i-x,j-y)/(n*.52*w) for (x,y),w in zip(hubs,size))
    for i in range(n+1):
        for j in range(n+1):
            value = intensity(i,j)+.1*sin(i+phase)+.08*cos(j+twist)
            if (i,j) in reserved or value>growth.uniform(.06,.32):
                grid.add_node((i,j))
    for i,j in list(grid):
        for p in ((i+1,j),(i,j+1)):
            if p in grid and not (river and i==split and p[0]!=i):
                grid.add_edge((i,j),p)
    grid.add_edges_from(sorted(diagonals.values()))
    bridges = set()
    if river:
        rows = [hubs[0][1]]
        while len(rows)<d['bridges']:
            rows.append(max((j for j in range(1,n) if j not in rows),
                            key=lambda j:min(abs(j-y) for y in rows)+.6*intensity(split,j)))
        bridges = {((split,j),(split+1,j)) for j in rows}
        grid.add_edge((split,rows[0]),(split+1,rows[0]))
    # Connect isolated pockets to the nearest built street, never across water.
    while not nx.is_connected(grid):
        largest = max(nx.connected_components(grid),key=len)
        _,a,b = min((abs(i-x)+abs(j-y),(i,j),(x,y)) for i,j in grid if (i,j) not in largest
                    for x,y in largest if not river or (i<=split)==(x<=split))
        i,j = a
        while (i,j)!=b:
            p = (i+(1 if i<b[0] else -1),j) if i!=b[0] else (i,j+(1 if j<b[1] else -1))
            grid.add_edge((i,j),p)
            i,j = p

    # Preserve an uninterrupted route between each center and the main hub.
    for p in hubs[1:]:
        route(nx.shortest_path(grid,hubs[0],p),main)
    main |= bridges
    fixed = main | circuits
    runs = growth.random((2,n+1))
    for a,b in grid.edges:
        vertical = a[0]==b[0]
        priority = .48*runs[int(vertical),a[0] if vertical else a[1]]+.52*growth.random()
        priority += .24*(intensity(*a)-.5)
        grid[a][b]['weight'] = -2 if edge(a,b) in fixed else -priority
    roads = nx.minimum_spanning_tree(grid)
    for a,b,cost in grid.edges(data='weight'):
        if cost < -(1-d['connectivity']/100):
            roads.add_edge(a,b)

    roads.add_edges_from(sorted(bridges))
    nodes = sorted(roads)
    ids = {p:i for i,p in enumerate(nodes)}
    graph = nx.relabel_nodes(roads,ids)
    arcs, _ = orient(graph,d['direction']/100,traffic)
    def curve(a,b):
        x,y = a
        return tuple(project(x+(b[0]-x)*t/4,y+(b[1]-y)*t/4) for t in range(5))
    links = tuple(Link(str(u),str(v),curve(nodes[u],nodes[v])) for u,v in arcs)
    g = compile_graph(Drawing(links,protected=tuple(map(str,range(len(nodes))))),Frame(half_m=h))
    if len(g.nodes)!=len(nodes) or not nx.is_strongly_connected(nx.DiGraph((a.u,a.v) for a in g.arcs)):
        raise ValueError('Disconnected streets')
    lookup = {tuple(np.rint(np.round(np.asarray(project(*p))*1000,6))/1000):p for p in nodes}
    keys = [edge(lookup[g.nodes[r.u]],lookup[g.nodes[r.v]]) for r in g.roads]
    row['info'] = dict(centers=[project(*p) for p in hubs],water=water,
                       primary=[i for i,k in enumerate(keys) if k in fixed],
                       bridges=[i for i,k in enumerate(keys) if k in bridges])
    return g, domain
