"""Check display order and export permitted movement along every real polyline."""
import json
import engine as e
from library import shape

from atlus.simulation.r4_demand import snap, sample
from atlus.simulation.policy_v2 import realize
from atlus.simulation.routing_v2 import assign, Bank, Trip, Position

def illustration(g,domain,pattern):
    # Fixed illustration seed, independent of every presentation run.
    offers=sample(domain,pattern,91827364,192)
    ids,pos,_=snap(g,offers.xy,500)
    trips=tuple(Trip(Position(int(ids[i,0]),pos[i,0]),Position(int(ids[i,1]),pos[i,1]),
                     float(offers.metres[i]),0) for i in e.np.flatnonzero(ids.min(axis=1)>=0))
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
        if len(paths)==48:break
    return paths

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
