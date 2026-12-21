"""Planar road synthesis with explicit orbital cycles and adjustable topology."""
import json,math
from pathlib import Path
import numpy as np
import networkx as nx
import shapely as sh
from scipy.spatial import Delaunay
from atlus.simulation.graph_v2 import Drawing,Link,Frame,compile_graph
from atlus.simulation.r4_demand import Domain
from atlus.simulation.c1_plan import seed,DENSITY

PROFILES=json.loads(Path(__file__).with_name('profiles.json').read_text())
LIMITS=dict(nodes=(50,400),degree=(2,4),centers=(1,5),density=(0,100),rings=(0,3),
            radial=(0,100),axes=(0,100),warp=(0,100),branches=(0,100),direction=(0,70))

def scenario(spec):
    width=float(spec['km'])
    number=spec['seed']
    if width not in (1,2.5,4,5) or type(number)!=int or not 0<=number<=999999:
        raise ValueError('Invalid dimensions')
    design={k:spec[k] for k in LIMITS}
    for key,(low,high) in LIMITS.items():
        v=design[key]
        if (type(v)!=int and not (key=='degree' and type(v)==float)) or not low<=v<=high:
            raise ValueError('Invalid '+key)
    ref=spec.get('reference','')
    if not isinstance(ref,str) or (ref and ref not in PROFILES):
        raise ValueError('Unknown city')
    design.update(reference=ref,seed=number)
    return dict(kind='spatial',km=width,design=design,area=width**2,
                seeds=[seed(f'spatial/{number}/{i}') for i in range(2)],
                loads=[round(50*width)*m for m in DENSITY])

def place(d,rng,profile):
    n=d['nodes']
    warp=d['warp']/100
    count=d['centers']
    centers=np.zeros((count,2))
    if count>1:
        t=np.arange(count)*math.tau/count+rng.uniform(0,math.tau)
        centers=np.column_stack([np.cos(t),np.sin(t)])*rng.uniform(.35,.66,(count,1))
    points=list(centers)
    loops=set()
    phase=rng.uniform(0,math.tau,3)
    # Nested scaled copies of a seed-specific star-shaped boundary.
    for j in range(d['rings']):
        radius=.83*(j+1)/d['rings']
        m=max(7,round(math.pi*radius*math.sqrt(n)*.88))
        start=len(points)
        for k in range(m):
            t=math.tau*k/m
            a=radius*(1+warp*(.12*math.cos(3*t+phase[0])+.065*math.sin(5*t+phase[1])))
            points.append([a*math.cos(t),a*(1-.32*warp)*math.sin(t)+.08*warp*a*math.cos(t+phase[2])])
            loops.add(tuple(sorted((start+k,start+(k+1)%m))))
    grid=np.array(profile['grid'],float) if profile else None
    if profile:
        grid=(grid+.2*grid.mean());grid/=grid.sum()
    # Farthest of several proposals prevents nearly coincident intersections.
    p=np.empty((n,2));p[:len(points)]=points
    for i in range(len(points),n):
        clustered=rng.random()<d['density']/100
        if clustered and profile:
            cells=rng.choice(36,size=14,p=grid)
            q=(np.column_stack([cells%6,cells//6])+rng.random((14,2)))/3-1
        elif clustered:
            q=rng.normal(centers[rng.integers(count)],.29,(14,2))
        else:
            q=rng.uniform(-1,1,(14,2))
        q=np.clip(q,-.995,.995)
        dist=np.sum((q[:,None]-p[:i])**2,axis=2).min(axis=1)
        p[i]=q[np.argmax(dist)]
    return p,loops,centers

def topology(p,loops,centers,d,rng,profile):
    n=len(p)
    triangles=Delaunay(p).simplices
    edges=sorted({tuple(sorted((int(t[i]),int(t[i-1])))) for t in triangles for i in range(3)}-loops)
    if loops:
        rim=sh.linestrings(p[np.array(sorted(loops))])
        blocked=sh.STRtree(rim).query(sh.linestrings(p[np.array(edges)]),predicate='crosses')[0]
        bad=set(blocked.tolist())
        edges=[edge for i,edge in enumerate(edges) if i not in bad]
    axis=profile['axis'] if profile else 0
    scores={}
    for a,b in edges:
        v=p[b]-p[a]
        mid=(p[b]+p[a])/2
        delta=mid-centers
        normal=delta[np.argmin((delta**2).sum(axis=1))]
        angle=math.atan2(v[1],v[0])
        aligned=(1-math.cos(4*(angle-axis)))/2
        transverse=math.sin(angle-math.atan2(normal[1],normal[0]))**2
        scores[a,b]=(np.linalg.norm(v)*math.sqrt(n)/2 + d['axes']*.019*aligned
                      + d['radial']*.018*transverse + rng.random()*.006*d['warp'])
    tree=nx.Graph()
    tree.add_nodes_from(range(n))
    tree.add_edges_from(sorted(loops))
    components=nx.utils.UnionFind(range(n))
    for a,b in sorted(loops):components.union(a,b)
    options=[]
    for a,b in sorted(edges,key=scores.get):
        if components[a]!=components[b]:
            components.union(a,b);tree.add_edge(a,b)
        else:options.append((a,b))
    if not nx.is_connected(tree):raise ValueError('Could not join regions')
    target=round(n*d['degree']/2)
    # Penalize tying off a leaf when branching is high. Otherwise fill dead ends first.
    def cost(edge):
        a,b=edge
        penalty=sum((d['branches']/100-.55)*3 if tree.degree[i]==1 else
                    .18*max(0,tree.degree[i]-2) for i in (a,b))
        return scores[edge]+penalty
    ranked=sorted(options,key=cost)
    count=max(0,target-tree.number_of_edges())
    for a,b in ranked[:count]:
        tree.add_edge(a,b)
    if profile and count:
        # Exchange only cycle edges so connectivity and prescribed rings survive.
        # Fit the measured fractions in degrees 1,2,3,4,5+ using bounded local swaps.
        actual=np.bincount([min(5,v) for _,v in tree.degree()],minlength=6)[1:]
        residual=actual-n*np.array(profile['hist'])
        selected=ranked[:count]
        unused=ranked[count:]
        for _ in range(25*n):
            if not unused:break
            i,j=int(rng.integers(len(selected))),int(rng.integers(len(unused)))
            old,new=selected[i],unused[j]
            if scores[new]>scores[old]+1.25:continue
            change=np.zeros(5)
            for v in set(old+new):
                before=tree.degree[v]
                after=before+int(v in new)-int(v in old)
                change[min(5,before)-1]-=1
                change[min(5,after)-1]+=1
            if change@(2*residual+change)<-1e-8:
                tree.remove_edge(*old)
                tree.add_edge(*new)
                residual+=change
                selected[i],unused[j]=new,old
    return tree

def orient(graph, fraction, rng):
    # Orient only non-bridges. DFS tree arcs go outward and back edges return.
    bridges={tuple(sorted(e)) for e in nx.bridges(graph)}
    dfs=set(nx.dfs_edges(graph,0))
    order={v:i for i,v in enumerate(nx.dfs_preorder_nodes(graph,0))}
    candidates=sorted({tuple(sorted(e)) for e in graph.edges}-bridges)
    rng.shuffle(candidates)
    directed=set(candidates[:round(graph.number_of_edges()*fraction)])
    arcs=[]
    for a,b in sorted(graph.edges):
        u,v=sorted((a,b),key=order.get)
        if (u,v) not in dfs:u,v=v,u
        arcs.append((u,v))
        if tuple(sorted((a,b))) not in directed:
            arcs.append((v,u))
    return arcs,len(bridges)

def network(row):
    d=row['design']
    rng=np.random.default_rng(d['seed'])
    ref=PROFILES.get(d['reference'])
    p,loops,centers=place(d,rng,ref)
    graph=topology(p,loops,centers,d,rng,ref)
    arcs,bridge_count=orient(graph,d['direction']/100,rng)
    links=[]
    coords=[tuple(v) for v in p*(row['km']*475)]
    for u,v in arcs:
        links.append(Link(str(u),str(v),(coords[u],coords[v])))
    drawing=Drawing(tuple(links),protected=tuple(map(str,range(len(p)))))
    g=compile_graph(drawing,Frame(half_m=500*row['km']))
    if len(g.nodes)!=len(p) or not nx.is_strongly_connected(nx.DiGraph((a.u,a.v) for a in g.arcs)):
        raise ValueError('Layout could not be connected')
    ix={tuple(np.rint(np.round(np.asarray(v)*1000,6))/1000):i for i,v in enumerate(coords)}
    orbital=[i for i,r in enumerate(g.roads) if tuple(sorted((ix[g.nodes[r.u]],ix[g.nodes[r.v]]))) in loops]
    degrees=[v for _,v in graph.degree()]
    row['info']=dict(orbital=orbital,centers=coords[:d['centers']],degree=2*len(g.roads)/len(p),
                     cycles=len(g.roads)-len(p)+1,bridges=bridge_count,leaves=degrees.count(1),
                     hist=[sum(min(v,5)==k for v in degrees) for k in range(1,6)])
    return g,Domain.square(row['km'])
