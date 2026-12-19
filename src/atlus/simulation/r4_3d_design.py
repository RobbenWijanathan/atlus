"""Outcome-blind generation of split-safe, directed road edits."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import networkx as nx
from .r4_layouts import Design,build
from .graph_v2 import Drawing,Link,compile_graph
from .ann_v2_r3_edits import signatures,rank
from .r4_infrastructure import scenarios,edit_scenario
from .r4_3c_controls import settings,digest,REPORT,table
from .r4_3c_corrected import version as previous
from .r4_simulation import sha,dump

ROOT = Path('dataset/outputs/r4-phase3d')
FAMILIES = ('grid','organic','hierarchy')
WIDTHS = (2.5,5.,10.,20.)
EDITS = ('addition','removal','reversal','crossing')
PATTERNS = ('local','distributed','cross')
PROTOCOL = REPORT/'r4_3d_protocol.md'


@lru_cache(None)
def version():
    return {**previous(),**{k:sha(Path(__file__).with_name(k+'.py')) for k in
            ('r4_3d_design','r4_infrastructure','r4_3c_rotation')}}


def skeleton(g):
    near = [set() for _ in g.nodes]
    for r in g.roads:
        near[r.u].add(r.v)
        near[r.v].add(r.u)
    colors = [len(ns) for ns in near]
    for _ in range(4):
        colors = [digest([colors[i],sorted(colors[j] for j in ns)]) for i,ns in enumerate(near)]
    return digest(sorted(colors))


def slots():
    for block in range(5):
        for f,w,e in product(range(3),range(4),range(4) if block<4 else [0]):
            yield dict(block=block+1,family=FAMILIES[f],km=WIDTHS[w],
                       edit=EDITS[e] if block<4 else 'disconnect',
                       split='stress' if block==4 else 'validation' if block==3 else 'train',
                       side=(8,11,14,18)[(block+e+f)%4]+w,
                       pattern=PATTERNS[(block+e+w+f)%3])


def alter(g,kind,seed):
    names = tuple(str(i) for i in range(len(g.nodes)))
    shapes = signatures(g)
    roads = [i for i,r in enumerate(g.roads) if len(r.arcs)==(1 if kind=='reversal' else 2)]
    if kind in ('crossing','disconnect'):
        # The lattice split is between the two consecutive central columns.
        n = int(len(g.nodes)**.5)
        mid = sorted(pt[0] for pt in g.nodes)[(n//2)*n]
        roads = [i for i in roads if (g.nodes[g.roads[i].u][0]<mid)!=(g.nodes[g.roads[i].v][0]<mid)]
    for i in sorted(roads,key=lambda r:rank('3d',seed,kind,r)):
        edges = [(a.u,a.v) for a in g.arcs if a.road!=i]
        if kind=='reversal':
            a = g.arcs[g.roads[i].arcs[0]]
            edges.append((a.v,a.u))
        h = nx.DiGraph()
        h.add_nodes_from(range(len(names)))
        h.add_edges_from(edges)
        if kind=='disconnect':
            if nx.number_weakly_connected_components(h)!=2:
                continue
        elif not nx.is_strongly_connected(h):
            continue
        links = []
        for a,(level,line) in zip(g.arcs,shapes):
            u,v = a.u,a.v
            if a.road==i:
                if kind!='reversal':
                    continue
                u,v,line = v,u,line[::-1]
            links.append(Link(names[u],names[v],line,g.roads[a.road].access,level))
        other = compile_graph(Drawing(tuple(links),tuple(zip(names,g.nodes)),names),g.frame)
        removed = {shapes[j] for j in g.roads[i].arcs}
        expected = set(shapes)-removed
        if kind=='reversal':
            expected.update((l,line[::-1]) for l,line in removed)
        if other.nodes!=g.nodes or set(signatures(other))!=expected:
            raise RuntimeError('Unplanned geometry drift')
        a,b = (other,g) if kind in ('addition','crossing') else (g,other)
        return a,b,i
    raise ValueError('No feasible edit')


def draw(slot,seed):
    variant = seed//100+slot['block']+WIDTHS.index(slot['km'])+2*FAMILIES.index(slot['family'])
    redundancy = (.35,.50,.65,.8)[variant%4]
    n = slot['side']
    crossings = {'crossing':2,'disconnect':1}.get(slot['edit'],max(2,n//2))
    oneway = (.05,.10,.15)[int(rank('direction',seed)[:8],16)%3]
    d = Design(slot['family'],n,slot['km'],seed,redundancy,crossings,oneway)
    a,b,i = alter(build(d),slot['edit'],seed)
    return a,b,i,d


def controls(a,b,slot,ordinal):
    options = list(scenarios(a))
    pairs = [(options[0],edit_scenario(options[0],b))]
    if slot['edit']!='disconnect':
        pool = options[1:]
        if not pool:
            raise ValueError('No applicable alternative')
        for i in range(len(pool)):
            p = pool[(ordinal+i)%len(pool)]
            try:
                q = edit_scenario(p,b)
            except ValueError as exc:
                if 'incompatible with structural reachability' not in str(exc):
                    raise
                continue
            if settings(q.policy)==settings(pairs[0][1].policy):
                continue
            pairs.append((p,q))
            break
        if len(pairs)!=2:
            raise ValueError('No distinct preserved control')
    return pairs


def generate():
    seen = set()
    rejected = []
    result = []
    for i,slot in enumerate(slots()):
        for attempt in range(20):
            seed = 700000+100*i+attempt
            try:
                a,b,road,d = draw(slot,seed)
                keys = [skeleton(a),skeleton(b)]
                if seen.intersection(keys):
                    raise ValueError('Related skeleton')
                pairs = controls(a,b,slot,i)
            except ValueError as exc:
                rejected.append(dict(index=i,seed=seed,reason=str(exc)))
                continue
            seen.update(keys)
            result.append(dict(**slot,index=i,seed=seed,road_in_source=road,
                       redundancy=d.redundancy,one_way=d.one_way,crossings=d.crossings,
                       parent=a.digest,child=b.digest,parent_topology=keys[0],child_topology=keys[1],
                       alternative=pairs[-1][0].rule if len(pairs)>1 else '',
                       policy_hash=digest([[settings(s.policy) for s in pair] for pair in pairs])))
            break
        else:
            raise RuntimeError((i,rejected[-3:]))
        if len(result)%24==0:
            print(len(result),len(rejected),flush=True)
    return result,rejected


def restore(row):
    a,b,i,_ = draw(row,row['seed'])
    pairs = controls(a,b,row,row['index'])
    if (a.digest!=row['parent'] or b.digest!=row['child'] or i!=row['road_in_source']
            or digest([[settings(s.policy) for s in pair] for pair in pairs])!=row['policy_hash']):
        raise ValueError('Reconstruction drift')
    return pairs


def registry():
    obj = json.loads((REPORT/'r4_3d_design.json').read_bytes())
    if obj['version']!=version() or obj['protocol']!=sha(PROTOCOL) or obj['digest']!=digest(obj['rows']):
        raise ValueError('Changed registry')
    return obj['rows']


def main():
    rows,rejected = generate()
    if len({r[k] for r in rows for k in ('parent','child')})!=2*len(rows):
        raise ValueError('Repeated drawing')
    table(REPORT/'r4_3d_parents.csv',rows)
    dump(REPORT/'r4_3d_design.json',dict(rows=rows,rejected=rejected,digest=digest(rows),
                                      protocol=sha(PROTOCOL),version=version()))


if __name__=='__main__':
    main()
