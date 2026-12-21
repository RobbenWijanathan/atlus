"""Convert frozen street growth into the same directed graph for preview and scoring."""
from functools import lru_cache
from threading import Lock
import networkx as nx
import numpy as np
from scipy.ndimage import gaussian_filter
import streets
from atlus.simulation.graph_v2 import Drawing, Link, Frame, compile_graph
from atlus.simulation.r4_demand import Domain
from atlus.simulation.c1_plan import seed, DENSITY

# Order matches the eight fields consumed by streets.local_fields.
LEVELS = ('angles','smooth','links','parent','hierarchy','orientation','forks','oneWay')
FIELDS = {key:(key, prefix+'Spread', prefix+'Shape', prefix+'Scale')
          for key,prefix in zip(LEVELS,('angle','smooth','link','parent','hierarchy','orientation','fork','oneWay'),strict=True)}
FIELDS['amount']=('amount','concentration','densityShape','patch')
DEFAULTS=dict(amount=20, concentration=65, densityShape=50, patch=45, links=70, angles=75,
              smooth=60, parent=72.5, hierarchy=65, orientation=48, forks=58, oneWay=12)
for key in LEVELS:
    DEFAULTS.update(zip(FIELDS[key][1:],(0,50,45),strict=True))

SKEW={'amount':'densitySkew','angles':'angleSkew','parent':'parentSkew'}
DEFAULTS.update({field:50 for field in SKEW.values()})

FAMILIES={key:FIELDS[key][2].removesuffix('Shape')+'Family'
          for key in ('amount','angles','parent','smooth','hierarchy','orientation')}

def shape_parameters(design,key):
    return (design[FIELDS[key][2]]/100,design.get(SKEW.get(key),50)/100,design.get(FAMILIES.get(key),0))

def distribution(spec):
    design=scenario(spec)['design']
    key=spec['property']
    level,spread,_,scale=(design[name]/100 for name in FIELDS[key])
    shape=shape_parameters(design,key)
    seed=design['seed']
    if key=='amount':
        # Density controls the total budget separately from relative intensity.
        values=.05+.95*streets.profile(1.,spread*.55,shape,12.)
        values=values/values.mean()
        limit=12.
    else:
        seed+=1907+197*LEVELS.index(key)
        values=streets.profile(level,spread,shape)
        limit=1.
    rank=streets.field(seed,scale)
    field=values[np.rint(rank*(streets.N-1)).astype(int)]
    # World coordinates are x,y with north up. Canvas rows start at the top.
    pixels=np.rint(np.clip(field.T[::-1]/limit,0,1)*255).astype(int)
    # Show realized moments of the 4096 input cells, including density's floor.
    sd=values.std()
    z=(values-values.mean())/sd if sd>1e-10 else None
    low,high=0.,limit
    if shape[2] and z is not None:
        # Zoom the frequency plot only. Keep the spatial color scale fixed.
        low=float(np.floor(values.min()*100)/100)
        high=float(np.ceil(values.max()*100)/100)
    return dict(low=low,high=high,skewness=float(np.mean(z**3)) if z is not None else None,
                kurtosis=float(np.mean(z**4)) if z is not None else None,
                bins=np.histogram(values,bins=48,range=(low,high))[0].tolist(),
                pixels=pixels.ravel().tolist())

RETIRED={'linkShape','forkShape','oneWayShape','forkSpread','forkScale','oneWaySpread','oneWayScale'}
_lock=Lock()

def scenario(spec):
    number=spec['seed']
    if type(number)!=int or not 0<=number<=999999:raise ValueError('seed')
    design={k:(v if k in RETIRED else spec.get(k,v)) for k,v in DEFAULTS.items()}
    design.update({name:spec.get(name,0) for name in FAMILIES.values()})
    if any(type(v) not in (int,float) or not 0<=v<=100 for v in design.values()):raise ValueError('street settings')
    return dict(kind='grown',design=dict(seed=number,**design),km=2.5,area=6.25,
                seeds=[seed(f'city/{number}/{i}') for i in range(2)],loads=[125*m for m in DENSITY])

def network(row):
    with _lock:
        g,d,stages=build(**row['design'])
    row['info']=dict(primary=[],centers=[],bridges=[],water=[])
    row['stages']=stages
    return g,d

def district(graph):
    # Weight physical street length once, independent of segmentation, lanes
    # or travel direction. Smooth at neighbourhood scale (150 m).
    grid=np.zeros((50,50))
    for road in graph.roads:
        if not road.access:continue
        pts=np.asarray(road.points)
        delta=np.diff(pts,axis=0)
        lengths=np.linalg.norm(delta,axis=1)
        counts=np.maximum(1,np.ceil(lengths/25).astype(int))
        steps=np.arange(counts.sum())-np.repeat(counts.cumsum()-counts,counts)
        t=(steps+.5)/np.repeat(counts,counts)
        xy=np.repeat(pts[:-1],counts,axis=0)+np.repeat(delta,counts,axis=0)*t[:,None]
        cells=np.clip(((xy+1250)//50).astype(int),0,49)
        np.add.at(grid,tuple(cells.T),np.repeat(lengths/counts,counts))
    density=gaussian_filter(grid,3,mode='constant')
    peak=np.array(np.unravel_index(density.argmax(),grid.shape))
    square=Domain.square(2.5)
    return Domain(square.polygon,tuple((peak+.5)*50-1250),square.coverage)

@lru_cache(maxsize=8)
def build(seed,**design):
    values=[design[k] for k in ('amount','concentration','patch','links','angles','smooth')]
    spread,scales=([design[FIELDS[key][i]]/100 for key in LEVELS] for i in (1,3))
    shapes=[shape_parameters(design,key) for key in LEVELS]
    c=streets.generate(seed,values,record=True,layout=streets.reference([20,65,45,70,75,60]),
        preference=design['parent']/50-1,hierarchy=design['hierarchy']/100,
        locality=design['orientation']/100,fork=design['forks']/100,
        oneway=design['oneWay']/100,spread=spread,shapes=shapes,scales=scales,
        density_shape=shape_parameters(design,'amount'))
    arcs=[]
    def name(p):return str(tuple(round(round(x*1000,6)) for x in p))
    for r,sign in zip(c['roads'],c['signs'],strict=True):
        path=tuple((x-1250,y-1250) for x,y in r)
        u,v=name(path[0]),name(path[-1])
        # compile_graph rounds to millimetres. Fragments entirely within
        # one rounded node carry no movement. Preserve genuine loops for validation.
        if u==v and all(name(p)==u for p in path[1:-1]):continue
        if sign>=0:arcs.append(Link(u,v,path))
        if sign<=0:arcs.append(Link(v,u,path[::-1]))
    graph=compile_graph(Drawing(tuple(arcs)),Frame(half_m=1250))
    if not nx.is_strongly_connected(nx.DiGraph((a.u,a.v) for a in graph.arcs)):
        raise ValueError('Disconnected streets')
    return graph,district(graph),c['snapshots']

