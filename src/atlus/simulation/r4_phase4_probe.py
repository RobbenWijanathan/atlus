"""Measure static input support on the registered training panel only."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
from statistics import mean
import zipfile
import numpy as np
from .r4_phase4 import REPORT,PREFIX,BUNDLE,LOCK,sha,table,dump
from .r4_demand import Domain,sample,snap
from .r4_score import utility
from .graph_v2 import Graph,Arc,Road,Frame
from .routing_v2 import assign,Bank,Trip,Position

SEEDS = (4100001,4100002)
N = 1024


def load(z,f):
    raw = json.loads(z.read('train/graphs/'+f['graph']+'.json'))
    raw.update(frame=Frame(**raw['frame']),roads=tuple(Road(**x) for x in raw['roads']),
               arcs=tuple(Arc(**x) for x in raw['arcs']))
    control = json.loads(z.read('train/controls/'+f['controls']+'.json'))
    if set(control['speeds'])!={40} or raw['digest']!=f['graph'] or int(f['radius'])!=500:
        raise ValueError('Unexpected primary specification')
    return Graph(**raw),control['mask']


def static(g,mask,offers):
    ids,pos,walks = snap(g,offers.xy,500)
    keep = np.flatnonzero(ids.min(axis=1)>=0)
    trips = tuple(Trip(Position(int(ids[i,0]),pos[i,0]),Position(int(ids[i,1]),pos[i,1]),
                       float(offers.metres[i]),int(offers.scheduled[i])) for i in keep)
    routes = assign(g,mask,Bank(g.digest,trips)).routes
    u = np.zeros(len(offers.scheduled))
    distance = np.full_like(u,-1.)
    visits = 0
    for i,r in zip(keep,routes,strict=True):
        if r is None or r.metres<=1e-5:
            distance[i] = 0.
            continue
        visits+=len(r.arcs)
        distance[i] = r.metres
        u[i] = utility(float(offers.metres[i]),r.metres*.09+.72*sum(walks[i]))
    return u,distance,visits


def measure(task):
    group,base,parent,child = task
    with zipfile.ZipFile(BUNDLE) as z:
        a,b = load(z,parent),load(z,child)
    out = []
    for seed in SEEDS:
        bank = sample(Domain.square(float(parent['km'])),'inbound',seed,N)
        p,d,v = static(*a,bank)
        c,e,w = static(*b,bank)
        out.append(dict(group=group,base=base,seed=seed,parent=p.mean(),child=c.mean(),
                        delta=(c-p).mean(),changed=int((np.abs(d-e)>1e-5).sum()),
                        visits_parent=v,visits_child=w))
    return out


def main():
    if sha(BUNDLE)!=LOCK:
        raise ValueError('Unregistered dataset')
    with zipfile.ZipFile(BUNDLE) as z:
        def read(name):
            return list(csv.DictReader(io.StringIO(z.read('train/'+name+'.csv').decode())))
        features = {x['key']:x for x in read('inputs')}
        labels = {x['key']:float(x['points']) for x in read('labels')}
        groups = defaultdict(dict)
        for p in read('pairs'):
            if p['workload']=='inbound' and p['rule']=='PFA' and p['offered'] in ('125','2000'):
                groups[p['group']][p['offered']] = p
    tasks = []
    for group,both in groups.items():
        for role in ('parent','child'):
            a,b = (features[both[n][role]] for n in ('125','2000'))
            if any(a[k]!=b[k] for k in ('km','graph','controls')):
                raise ValueError('Not a matched demand comparison')
        p = both['125']
        tasks.append((group,p['base'],features[p['parent']],features[p['child']]))
    if len(tasks)!=232:
        raise ValueError('Missing groups')
    results = []
    with ProcessPoolExecutor(5) as pool:
        for rows in pool.map(measure,tasks,chunksize=2):
            results.extend(rows)
    table(REPORT/(PREFIX+'probes.csv'),results)
    by_base = defaultdict(list)
    quiet = 0
    for a,b in zip(results[::2],results[1::2],strict=True):
        quiet+=int(a['changed']+b['changed']==0)
        row = dict(delta_gap=abs(a['delta']-b['delta']),
                   score_gap=mean(abs(a[k]-b[k]) for k in ('parent','child')))
        for load_id,p in groups[a['group']].items():
            row['score_mae_'+load_id] = mean(abs(labels[p[k]]-(a[k]+b[k])/2) for k in ('parent','child'))
            row['edit_mae_'+load_id] = abs(float(p['delta'])-(a['delta']+b['delta'])/2)
            row['zero_mae_'+load_id] = abs(float(p['delta']))
        by_base[a['base']].append(row)
    summary = {k:mean(mean(x[k] for x in rows) for rows in by_base.values()) for k in row}
    summary.update(quiet=quiet,bases=len(by_base),groups=len(groups),
                   max_visits=max(x[k] for x in results for k in ('visits_parent','visits_child')))
    dump(REPORT/(PREFIX+'probe.json'),summary)
    print(summary)


if __name__=='__main__':
    main()
