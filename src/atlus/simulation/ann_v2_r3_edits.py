"""Development-only paired road designs and shared demand. Never launches SUMO."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .ann_v2_bundle import dump, sha
from .ann_v2_r3_audit import development
from .demand_v2 import Snapper, requests
from .geometry import ROOT, table
from .graph_v2 import Drawing, Link, compile_graph, from_catalog
from .layout_demand_v2 import fixed_area, matched
from .plan_inbound_v2 import REPORT, read, seed
from .policy_v2 import realize

DEST = ROOT/'r3_pairs_01'
CITY_EDITS = ('removal','reversal')


def rank(*parts):
    return sha256('|'.join(map(str,parts)).encode()).hexdigest()


def city_selection(rows):
    candidates = {}
    for r in sorted(rows,key=lambda r:r['city']):
        candidates.setdefault(r['group'],r)
    result = []
    for fold in range(1,6):
        eligible = [r for r in candidates.values() if r['fold']==fold]
        ordered = sorted(eligible,key=lambda r:rank('r3-city',r['group']))
        if len(ordered)<4:
            raise ValueError('Incomplete city panel')
        result.extend(ordered[:4])
    return result


def signatures(g):
    return [(g.roads[a.road].level,g.roads[a.road].points[::(-1 if a.reverse else 1)])
            for a in g.arcs]


def connectivity(g, road=None, edit=None):
    edges = []
    for a in g.arcs:
        if a.road!=road:
            edges.append((a.u,a.v))
        elif edit=='reversal':
            edges.append((a.v,a.u))
    n = len(g.nodes)
    u,v = np.array(edges,dtype=int).reshape(-1,2).T
    matrix = csr_matrix((np.ones(len(u)),(u,v)),shape=(n,n))
    weak = connected_components(matrix,directed=False,return_labels=False)
    return weak,connected_components(matrix,connection='strong')[1]


def preserves(before, after):
    if before[0]!=after[0]:
        return False
    # Every old strongly connected component must stay inside one new component.
    seen = {}
    return all(seen.setdefault(a,b)==b for a,b in zip(before[1],after[1]))


def modified(g, road, edit):
    names = tuple(map(str,range(len(g.nodes))))
    links = []
    for a,(level,line) in zip(g.arcs,signatures(g)):
        u,v = a.u,a.v
        if a.road == road:
            if edit=='removal':
                continue
            u,v,line = v,u,line[::-1]
        links.append(Link(str(u),str(v),line,g.roads[a.road].access,level))
    return compile_graph(Drawing(tuple(links),tuple(zip(names,g.nodes)),names))


def choose(g, group, edit):
    if edit not in CITY_EDITS or len(g.movements)!=sum(len(g.outgoing[a.v]) for a in g.arcs):
        raise ValueError('Expected a catalog drawing without structural bans')
    prior = connectivity(g)
    for i in sorted(range(len(g.roads)),key=lambda j:rank(group,edit,j)):
        r = g.roads[i]
        if (len(r.arcs)!=(2 if edit=='removal' else 1) or
                (edit=='removal' and r.level) or
                any(max(map(abs,g.nodes[j]))>=5000 for j in (r.u,r.v))):
            continue
        if not preserves(prior, connectivity(g,i,edit)):
            continue
        child = modified(g,i,edit)
        old = set(signatures(g))
        changed = {signatures(g)[k] for k in r.arcs}
        expected = old-changed
        if edit=='reversal':
            expected.update((level,shape[::-1]) for level,shape in changed)
        if child.nodes!=g.nodes or set(signatures(child))!=expected:
            raise ValueError('Unexpected secondary geometry change')
        return child,i
    return None,None


def inherited(parent, child, code):
    """Keep surviving links and unaffected junctions. Rebuild changed junctions."""
    if parent.nodes!=child.nodes:
        raise ValueError('Incompatible junction coordinates')
    prior, fresh = realize(parent,code),realize(child,code)
    keys = signatures(parent)
    old = {key:i for i,key in enumerate(keys)}
    new = signatures(child)
    origin = [old.get(key) for key in new]
    common = set(new)
    changed = set()
    for i,key in enumerate(keys):
        if key not in common:
            changed.update((parent.arcs[i].u,parent.arcs[i].v))
    for j,i in enumerate(origin):
        if i is None:
            changed.update((child.arcs[j].u,child.arcs[j].v))
    def links(a,b):
        return tuple(a[i] if i is not None else b[j] for j,i in enumerate(origin))
    junctions = tuple(kind if j in changed else prior.junctions[j]
                      for j,kind in enumerate(fresh.junctions))
    allowed = dict(zip(parent.movements, prior.movement_mask))
    mask = tuple(fresh.movement_mask[k] if child.arcs[a].v in changed
                 else allowed[origin[a],origin[b]]
                 for k,(a,b) in enumerate(child.movements))
    return replace(fresh, junctions=junctions,
                   priorities=links(prior.priorities,fresh.priorities),
                   speeds_kmh=links(prior.speeds_kmh,fresh.speeds_kmh),
                   movement_mask=mask),sorted(changed)


def city_graphs(record, row):
    parent = from_catalog(row)
    if parent.digest!=record['graph']:
        raise ValueError('Parent digest mismatch')
    graphs = {'parent':parent}
    roads = {}
    for edit in CITY_EDITS:
        child,road = choose(parent,record['group'],edit)
        roads[edit] = road
        if child is not None:
            graphs[edit] = child
    return graphs,roads


def standalone(graph, stream):
    bank = requests(graph,'inbound',stream)
    return np.array([(t.start.road,t.start.offset,t.end.road,t.end.offset,t.direct,t.depart)
                     for t in bank.trips])


def city_banks(record, graphs, roads):
    city = record['city']
    dest = DEST/city
    identity = dict(city=city,fold=record['fold'],group=record['group'],roads=roads,
                    edits=list(graphs),graphs={k:g.digest for k,g in graphs.items()})
    if dest.exists():
        current = json.loads((dest/'pair.json').read_bytes())
        if (current['identity']!=identity or len(current['banks'])!=2 or
                any(sha(dest/f'bank{i}.npz')!=b['sha256']
                    for i,b in enumerate(current['banks'],1))):
            raise ValueError('Changed city panel '+city)
        return current
    snappers = [Snapper(g) for g in graphs.values()]
    banks = []
    with TemporaryDirectory(dir=DEST) as tmp:
        folder = Path(tmp)/'panel'
        folder.mkdir()
        for i in (1,2):
            seeds = {k:seed('r3-city',city,k,i) for k in ('request','area','driver')}
            arrays = matched(snappers,seeds['request'])
            arrays.update(fixed_area(snappers,seeds['area']))
            separate = np.stack([standalone(g,seeds['request']) for g in graphs.values()])
            if not np.all(separate[:,:,5]==arrays['times']):
                raise ValueError('Unpaired departures')
            arrays['standalone'] = separate
            path = folder/f'bank{i}.npz'
            np.savez_compressed(path,**arrays)
            banks.append(dict(**seeds,sha256=sha(path)))
        manifest = dict(identity=identity,banks=banks)
        dump(folder/'pair.json',manifest)
        folder.rename(dest)
    return manifest


def build_cities():
    rows = {r['city_id']:r for r in read(Path('dataset/processed/city_manifest.csv'))}
    DEST.mkdir(parents=True,exist_ok=True)
    report = []
    for rec in city_selection(development()):
        city = rec['city']
        graphs,roads = city_graphs(rec,rows[city])
        manifest = city_banks(rec,graphs,roads)
        for name in ('parent',*CITY_EDITS):
            item = dict(city=city,group=rec['group'],fold=rec['fold'],edit=name,
                        road=roads.get(name),graph=graphs[name].digest if name in graphs else '',
                        status='selected' if name in graphs else 'no eligible road',
                        pair_sha256=sha(DEST/city/'pair.json'))
            for i,bank in enumerate(manifest['banks'],1):
                access = changed = ''
                if name in graphs:
                    col = list(graphs).index(name)
                    with np.load(DEST/city/f'bank{i}.npz') as f:
                        area = (f['area_roads']>=0).all(2)
                        access = int(area[:,col].sum())
                        trips = f['standalone']
                        # Local road numbers may shift, compare physical distances only.
                        changed = int((abs(trips[0,:,4]-trips[col,:,4])>1e-7).sum())
                item[f'area_accessible_{i}'] = access
                item[f'standalone_distance_changes_{i}'] = changed
            report.append(item)
        print(city,list(graphs),flush=True)
    table(REPORT/'ann_v2_r3_cities.csv',report)


if __name__=='__main__':
    build_cities()
