"""Compose independent local road graphs through stable boundary gateways."""
from collections import defaultdict
import math
import numpy as np
import networkx as nx
import shapely as sh
from scipy.spatial import Delaunay
import spatial as s

def scenario(spec):
    regions=spec['regions']
    if not isinstance(regions,list) or not 2<=len(regions)<=6:
        raise ValueError('Choose two to six regions')
    if spec['structure'] not in ('tree','mesh','belt') or type(spec['links'])!=int or not 1<=spec['links']<=4:
        raise ValueError('Invalid regional network')
    blocks=[]
    for region in regions:
        if not isinstance(region,dict):raise ValueError('Invalid region')
        local=s.scenario(dict(region,km=spec['km']))
        if not 56<=local['design']['nodes']<=100:raise ValueError('Choose 56–100 nodes per region')
        blocks.append(local['design'])
    row=s.scenario(dict(regions[0],seed=spec['seed'],km=spec['km']))
    row.update(kind='metro',blocks=blocks,structure=spec['structure'],links=spec['links'])
    return row

def partition(count,number):
    """Relax seeded Voronoi cells to limit slivers. The global seed owns the boundaries."""
    rng=np.random.default_rng(number)
    bounds=sh.box(-1,-1,1,1)
    xy=rng.uniform(-.88,.88,(count,2))
    for _ in range(3):
        parts=sh.voronoi_polygons(sh.multipoints(xy),extend_to=bounds,ordered=True)
        cells=[p.intersection(bounds) for p in parts.geoms]
        xy=np.array([p.centroid.coords[0] for p in cells])
    for c,cell in zip(xy,cells):
        # Cut corners twice to create stable, distinct road access points.
        poly=np.array(cell.exterior.coords[:-1])
        for _ in range(2):
            nxt=np.roll(poly,-1,axis=0)
            poly=np.stack([.75*poly+.25*nxt,.25*poly+.75*nxt],axis=1).reshape(-1,2)
        if len(poly)>20:poly=poly[np.arange(20)*len(poly)//20]
        yield c,c+(poly-c)*.89

def fit(p,c,boundary):
    """Deform radial coordinates to the local convex boundary, leaving room for portals."""
    a=boundary-c
    b=np.roll(a,-1,axis=0)-a
    normals=np.column_stack([b[:,1],-b[:,0]])
    planes=normals/np.sum(normals*a,axis=1)[:,None]
    radius=np.linalg.norm(p,axis=1)
    ratio=np.maximum((p@planes.T).max(axis=1),1e-9)
    return c+p*(.87*radius/(ratio*np.maximum(1,radius/.97)))[:,None]

def local_graph(design,center,boundary):
    rng=np.random.default_rng(design['seed'])
    ref=s.PROFILES.get(design['reference'])
    inside=design['nodes']-len(boundary)
    # A dense orbital design needs enough vertices for every ring and center.
    inner=dict(design,nodes=inside)
    p,loops,centers=s.place(inner,rng,ref)
    p=np.vstack((fit(p,center,boundary),boundary))
    hubs=fit(centers,center,boundary)
    graph=s.topology(p,loops,hubs,design,rng,ref)
    arcs,_=s.orient(graph,design['direction']/100,rng)
    return p,loops,arcs

def join(polygons,gates,coords,structure,limit):
    """Planar candidates between regions, filtered against every local street envelope."""
    ids=[i for group in gates for i in group]
    owner={v:j for j,group in enumerate(gates) for v in group}
    tri=Delaunay(coords[ids])
    edges={tuple(sorted((ids[t[i]],ids[t[i-1]]))) for t in tri.simplices for i in range(3)}
    pool=defaultdict(list)
    for a,b in sorted(edges):
        pair=tuple(sorted((owner[a],owner[b])))
        if pair[0]==pair[1]:continue
        line=sh.LineString(coords[[a,b]])
        if any(line.relate_pattern(hull,'T********') for hull in polygons):continue
        pool[pair].append((line.length,a,b))
    links=nx.Graph()
    for pair,candidates in pool.items():
        candidates.sort()
        links.add_edge(*pair,weight=candidates[0][0])
    if len(links)!=len(gates) or not nx.is_connected(links):
        raise ValueError('Regional connectivity failed')
    if structure=='tree':links=nx.minimum_spanning_tree(links)
    selected=set()
    for pair in sorted(links.edges):
        options=pool[tuple(sorted(pair))]
        used=set()
        for _ in range(min(len(options),limit)):
            length,a,b=min(options,key=lambda x:((x[1] in used)+(x[2] in used),x[0]))
            options.remove((length,a,b))
            used.update((a,b))
            selected.add((a,b))
    return selected

def network(row):
    count=len(row['blocks'])
    belt=row['structure']=='belt'
    scale=row['km']*(395 if belt else 475)
    coords=[];owners=[];arcs=[];loops=set();gates=[];polygons=[];centers=[]
    for j,((center,boundary),design) in enumerate(zip(partition(count,row['design']['seed']),row['blocks'])):
        p,rings,roads=local_graph(design,center,boundary)
        offset=len(coords)
        coords.extend(p*scale)
        owners.extend([j]*len(p))
        centers.append(tuple(center*scale))
        gates.append(list(range(len(coords)-len(boundary),len(coords))))
        polygons.append(sh.Polygon(boundary*scale))
        loops.update((a+offset,b+offset) for a,b in rings)
        arcs.extend((a+offset,b+offset) for a,b in roads)
    if belt:
        start=len(coords)
        gates.append(list(range(start,start+32)))
        for i in range(32):
            t=math.tau*i/32
            v=np.array([math.cos(t),math.sin(t)])
            coords.append(v*row['km']*475/(sum(v**8)**.125))
            owners.append(count)
            a,b=start+i,start+(i+1)%32
            loops.add(tuple(sorted((a,b))))
            arcs.extend([(a,b),(b,a)])
    coords=np.array(coords)
    connectors=join(polygons,gates,coords,row['structure'],row['links'])
    for a,b in sorted(connectors):arcs.extend([(a,b),(b,a)])
    points=list(map(tuple,coords))
    drawing=s.Drawing(tuple(s.Link(str(a),str(b),(points[a],points[b])) for a,b in arcs),
                      protected=tuple(map(str,range(len(coords)))))
    g=s.compile_graph(drawing,s.Frame(half_m=row['km']*500))
    if len(g.nodes)!=len(points) or not nx.is_strongly_connected(nx.DiGraph((a.u,a.v) for a in g.arcs)):
        raise ValueError('Network disconnected')
    if not sh.is_simple(sh.multilinestrings([r.points for r in g.roads])):
        raise ValueError('Overlapping roads')
    ix={tuple(v):i for i,v in enumerate(np.rint(np.round(coords*1000,6))/1000)}
    keys=[tuple(sorted((ix[g.nodes[r.u]],ix[g.nodes[r.v]]))) for r in g.roads]
    graph=nx.Graph(keys)
    degrees=[v for _,v in graph.degree()]
    row['info']=dict(orbital=[i for i,k in enumerate(keys) if k in loops],
        connectors=[i for i,k in enumerate(keys) if k in connectors],
        regions=[owners[a] if owners[a]==owners[b] else -1 for a,b in keys],
        centers=centers,degree=2*len(keys)/len(points),cycles=len(keys)-len(points)+1,
        bridges=sum(1 for _ in nx.bridges(graph)),leaves=degrees.count(1),
        hist=[sum(min(v,5)==i for v in degrees) for i in range(1,6)])
    return g,s.Domain.square(row['km'])
