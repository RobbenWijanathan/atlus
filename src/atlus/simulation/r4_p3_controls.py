"""Phase 3. Explicit signal assignment and audited inheritance for registered edits."""
from dataclasses import replace
from functools import lru_cache
import json
from math import dist,atan2
from tempfile import TemporaryDirectory

from .ann_v2_r3_edits import inherited
from .net_v2 import convert
from .policy_v2 import realize
from .r4_2b import layout
from .r4_layouts import Design, build
from .scale_layouts import INPUT,materialize,resize,compile_graph,Frame,REPORT,table
from .plan_inbound_v2 import read

WIDTH = dict(base=2.5,infill=2.5,removal=2.5,stretch=5.,growth=5.,branch=2.5,
             irregular1=2.5,irregular2=5.)
PARENTS = dict(infill='base',removal='base')
SEPARATION = 450.


@lru_cache(None)
def graph(name):
    km = WIDTH[name]
    if name=='branch':
        parent = 'branch-sparse-low-1'
        source = json.loads((INPUT/(parent+'.json')).read_bytes())
        g = compile_graph(resize(materialize(source,'parent'),.25),Frame(half_m=1250))
        expected = next(r['graph'] for r in read(REPORT/'scale_layouts.csv')
                        if r['parent']==parent and float(r['width_km'])==km)
        if g.digest!=expected:
            raise ValueError('Changed development source')
        return g
    if name.startswith('irregular'):
        first = name=='irregular1'
        return build(Design('organic',7 if first else 11,km,seed=81 if first else 82,
                            redundancy=.8 if first else .58,one_way=.10 if first else .20))
    return layout(km,9 if name in ('infill','growth') else 5,name=='removal')


def select(g,candidates,separation):
    """Prioritize high degree, then centrality by distance to centroid, then coordinates."""
    if not 0<separation<float('inf'):
        raise ValueError('Invalid separation')
    center = tuple(sum(col)/len(g.nodes) for col in zip(*g.nodes))
    def rank(i):
        return (-len(g.incoming[i])-len(g.outgoing[i]),dist(g.nodes[i],center),g.nodes[i])
    chosen = []
    for v in sorted(candidates,key=rank):
        if all(dist(g.nodes[v],g.nodes[u])>=separation for u in chosen):
            chosen.append(v)
    return frozenset(chosen)


def signal_ids(p):
    return frozenset(i for i,k in enumerate(p.junctions) if k=='traffic_light')


def place(p,chosen):
    controls = tuple('traffic_light' if i in chosen else 'priority' for i in range(len(p.junctions)))
    return replace(p,junctions=controls,layout=replace(p.layout,signals=frozenset(chosen)))


@lru_cache(None)
def policy(name,rule):
    g = graph(name)
    if rule in ('spaced','spaced300'):
        p = realize(g,'SFA')
        return place(p,select(g,signal_ids(p),SEPARATION if rule=='spaced' else 300.))
    if rule in ('keep_flat','keep_hierarchy'):
        code = 'SFA' if rule=='keep_flat' else 'SHA'
        parent = graph(PARENTS[name])
        if name=='removal':
            p,changed = inherited(parent,g,code)
            if len(changed)!=2:
                raise ValueError('Expected two changed junctions')
            return place(p,signal_ids(p))
        if name!='infill' or code!='SFA':
            raise ValueError('Unsupported edit')
        # Every parent segment has exactly two collinear child segments.
        for a in parent.arcs:
            u,v = parent.nodes[a.u],parent.nodes[a.v]
            if u not in g.nodes or v not in g.nodes:
                raise ValueError('Missing inherited junction')
            mid = tuple((x+y)/2 for x,y in zip(u,v))
            for x,y in ((u,mid),(mid,v)):
                if not any(g.nodes[g.arcs[j].v]==y for j in g.outgoing[g.nodes.index(x)]):
                    raise ValueError('Missing subdivided approach')
        old = realize(parent,code)
        fresh = realize(g,code)
        if len(set(fresh.priorities+old.priorities))!=1 or len(set(fresh.speeds_kmh+old.speeds_kmh))!=1:
            raise ValueError('Incompatible link settings')
        return place(fresh,{g.nodes.index(parent.nodes[i]) for i in signal_ids(old)})
    if rule not in ('PFA','SFA','SHA','S60'):
        raise ValueError('Unknown rule')
    p = realize(g,rule)
    return place(p,signal_ids(p))


def phase_keys(g,phases):
    """Address a movement by physical junction and two local approach bearings."""
    def bearing(i,arrival):
        a = g.arcs[i]
        pts = g.roads[a.road].points[::(-1 if a.reverse else 1)]
        u,v = pts[-2:] if arrival else pts[:2]
        return round(atan2(v[1]-u[1],v[0]-u[0]),8)
    result = {}
    for (u,v),seq in phases.items():
        i,j = int(u[1:]),int(v[1:])
        key = (g.nodes[g.arcs[i].v],bearing(i,True),bearing(j,False))
        if key in result:
            raise ValueError('Ambiguous phase identity')
        result[key] = seq
    return result


def check_inheritance(name,rule,phases):
    g,parent = graph(name),graph('base')
    code = 'SFA' if rule=='keep_flat' else 'SHA'
    with TemporaryDirectory() as tmp:
        _,prior = convert(parent,policy('base',code),tmp)
    changed = inherited(parent,g,code)[1] if name=='removal' else ()
    excluded = {parent.nodes[i] for i in changed}
    def stable(h,program):
        return {k:s for k,s in phase_keys(h,program).items() if k[0] not in excluded}
    before,after = stable(parent,prior),stable(g,phases)
    if not before or before!=after:
        raise ValueError('Inherited signal phase changes')
    return len(after)


def inventory():
    rows = []
    for name in WIDTH:
        g = graph(name)
        eligible = signal_ids(policy(name,'SFA'))
        for rule in ('PFA','SFA','spaced','spaced300','S60','SHA','keep_flat','keep_hierarchy'):
            if rule.startswith('keep') and (name not in PARENTS or (name=='infill' and rule!='keep_flat')):
                continue
            p = policy(name,rule)
            with TemporaryDirectory() as tmp:
                info,phases = convert(g,p,tmp)
                retained = check_inheritance(name,rule,phases) if rule.startswith('keep') else 0
            rows.append(dict(name=name,rule=rule,graph=g.digest,nodes=len(g.nodes),roads=len(g.roads),
                         lane_km=sum(a.length for a in g.arcs)/1000,signals=len(signal_ids(p)),
                         cycle=p.cycle,verified_turns=retained,warnings=info['warnings'],
                         **{f'spacing_{d}':len(select(g,eligible,d)) for d in (300,450,600)}))
    table(REPORT/'r4_p3_controls.csv',rows)


if __name__=='__main__':
    inventory()
