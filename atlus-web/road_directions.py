"""Check display order and export permitted movement along every real polyline."""
import engine as e
import json
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from library import shape

from atlus.simulation.r4_demand import snap, sample
from atlus.simulation.policy_v2 import realize
from atlus.simulation.routing_v2 import assign, Bank, Trip, Position

def neighbourhoods(g,domain):
    """Estimate activity from accessible street length, counting each road once."""
    x,y,u,v=domain.polygon.bounds
    cell=max(u-x,v-y)/64
    grid=np.zeros((64,64))
    starts=np.concatenate([np.asarray(r.points[:-1]) for r in g.roads if r.access])
    ends=np.concatenate([np.asarray(r.points[1:]) for r in g.roads if r.access])
    delta=ends-starts
    length=np.linalg.norm(delta,axis=1)
    n=np.maximum(1,np.ceil(length/(cell*.5)).astype(int))
    t=(np.arange(n.sum())-np.repeat(n.cumsum()-n,n)+.5)/np.repeat(n,n)
    xy=np.repeat(starts,n,axis=0)+np.repeat(delta,n,axis=0)*t[:,None]
    cells=np.clip(((xy-[x,y])/cell).astype(int),0,63)
    np.add.at(grid,tuple(cells.T),np.repeat(length/n,n))
    density=gaussian_filter(grid,3.8,mode='constant')
    density/=max(density.max(),1e-9)
    peaks=np.argwhere((density==maximum_filter(density,11)) & (density>=.38))
    hubs=[]
    for i,j in sorted(peaks,key=lambda p:-density[tuple(p)]):
        if all((i-a)**2+(j-b)**2>=13**2 for a,b in hubs):
            hubs.append((i,j))
    return density,np.array(hubs),np.array([x,y]),cell

def visual_trips(g,domain,pattern):
    # Visual choices only. Preserve the distance bands and favour endpoints near streets.
    offers=sample(domain,'distributed' if pattern=='inbound' else pattern,91827364,4096)
    grid,hubs,origin,cell=neighbourhoods(g,domain)
    xy=(offers.xy-origin)/cell
    dist,zone=cKDTree(hubs+.5).query(xy)
    density=grid[tuple(np.clip(xy.astype(int),0,63).transpose(2,0,1))]
    access=np.sqrt((density[:,0]+.04)*(density[:,1]+.04))
    if pattern=='inbound':
        # Keep a sharper focus than Distributed, with stronger centres drawing more arrivals.
        strength=grid[tuple(hubs.T)][zone[:,1]]
        weights=(.2+density[:,0])*strength**1.5*np.exp(-.5*(dist[:,1]/3.4)**2)
    elif pattern=='local':
        weights=access*(1+4*(zone[:,0]==zone[:,1]))/(1+(offers.metres/(9*cell))**2)
    elif pattern=='cross':
        middle=(xy[:,0]+xy[:,1])*.5
        centre=(np.array(domain.polygon.bounds[2:])-origin)/(2*cell)
        weights=access*(1+2*(zone[:,0]!=zone[:,1]))/(1+np.sum((middle-centre)**2,axis=1)/144)
    else:
        # A gentler bias gives less built-up districts a chance to appear.
        weights=access**.55
    rng=np.random.default_rng(91827365)
    chosen=rng.choice(len(weights),384,replace=False,p=weights/weights.sum())
    ids,pos,_=snap(g,offers.xy[chosen],500)
    metres=offers.metres[chosen]
    return tuple(Trip(Position(int(ids[i,0]),pos[i,0]),Position(int(ids[i,1]),pos[i,1]),
                      float(metres[i]),0) for i in np.flatnonzero(ids.min(axis=1)>=0))

def illustration(g,domain,pattern):
    trips=visual_trips(g,domain,pattern)
    mask=realize(g,'PFA').movement_mask
    turns={pair for pair,legal in zip(g.movements,mask) if legal}
    paths=[]
    for route in assign(g,mask,Bank(g.digest,trips)).routes:
        if route is None or route.metres<1:continue
        assert all((a,b) in turns for a,b in zip(route.arcs,route.arcs[1:]))
        arcs=[g.arcs[j] for j in route.arcs]
        assert all(a.v==b.u for a,b in zip(arcs,arcs[1:]))
        assert all(j in g.roads[g.arcs[j].road].arcs for j in route.arcs)
        # Signed one-based road indices, with partial start/end in travel direction.
        paths.append([round(route.depart_m/arcs[0].length,7),round(route.arrival_m/arcs[-1].length,7),
                      *[(-1 if a.reverse else 1)*(a.road+1) for a in arcs]])
    # Front-load paths reaching streets missed by earlier samples within each
    # small block. Keep every route so common corridors still get repeat traffic.
    seen=set()
    groups=[[] for _ in range(6)]
    for i in range(0,len(paths),6):
        block=paths[i:i+6]
        for j,path in enumerate(sorted(block,key=lambda p: -len(set(map(abs,p[2:]))-seen))):
            groups[j].append(path)
            seen.update(map(abs,path[2:]))
    return [path for group in groups for path in group]

def build():
    import catalog
    bank={}
    for name in ('library','samples'):
        cards=json.loads((e.HERE/(name+'.js')).read_text(encoding='utf8').split('=',1)[1].strip()[:-1])
        for k,c in cards.items():
            if c['kind']=='crop':
                g,domain=e.network(e.PLAN[k])
            elif c['kind']=='catalog':
                g,domain=catalog.network(catalog.scenario(k,c['km']))
                assert g.digest==c['graph'],k
            else:
                continue
            assert shape(g)['roads']==c['roads'], k
            flags={}
            for i,r in enumerate(g.roads):
                for j in r.arcs:
                    arc=g.arcs[j]
                    assert arc.road==i
                    assert (arc.u,arc.v)==((r.v,r.u) if arc.reverse else (r.u,r.v))
                allowed={g.arcs[j].reverse for j in r.arcs}
                assert allowed
                if len(allowed)==1:flags[i]=-1 if True in allowed else 1
            bank[k]=dict(directions=flags,paths=illustration(g,domain,c['pattern']))
            if not bank[k]['paths']:print('No routes',k,flush=True)
            if len(bank)%25==0:print(len(bank),flush=True)
    print(len(bank),'maps',sum(len(c['paths']) for c in bank.values()),'verified paths')
    (e.HERE/'directions.js').write_text('const flowBank='+json.dumps(bank,separators=(',',':'))+';')
if __name__=='__main__':build()
