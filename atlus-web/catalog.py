"""Separate exploratory GraphML samples from C1 validation. Never load protected scores."""
from pathlib import Path
import csv,json
import engine as e
import numpy as np
from atlus.simulation.graph_v2 import catalog_drawing,compile_graph,Drawing,Frame
from atlus.simulation.r4_demand import Domain
from atlus.simulation.c1_plan import seed,DENSITY
ROOT=e.ROOT
DATA=ROOT/'atlus-pre-c2/dataset'
OUT=ROOT/'atlus-surrogate/dataset'
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
sources={r['city']:r for r in rows(OUT/'reports/mobility_data_pilot/r4_sources.csv')}
used={r['group'] for r in json.loads((OUT/'outputs/c1/plan.json').read_bytes()) if 'city' in r}
catalog={r['city_id']:r for r in rows(DATA/'city_catalog.csv')}
eligible={k:r for k,r in catalog.items() if sources[k]['role']=='development'
          and sources[k]['quarantine_group']=='0' and sources[k]['r4_group'] not in used}
def draw(k):
    r=eligible[k]
    return catalog_drawing(dict(r,graph_path=DATA/r['graph_file']))
def scenario(k,km):
    if k not in eligible or km not in (3,5,7):raise ValueError('Unknown map')
    return dict(kind='catalog',city=k,km=km,pattern='distributed',loads=[50*km*m for m in DENSITY],
                seeds=[seed('web-catalog/'+k)])
def network(row,raw=None):
    if raw is None:raw,_=draw(row['city'])
    km=row['km']
    links=tuple(a for a in raw.links if np.abs(a.points).max()<=km*500)
    return compile_graph(Drawing(links),Frame(half_m=km*500)),Domain.square(km)
if __name__=='__main__':
    models=e.load()
    k='jakarta__indonesia'
    r=scenario(k,5)
    g,d=network(r)
    print(len(eligible),len(g.nodes),len(g.roads),len(g.arcs),flush=True)
    for level in (0,4):
        n=r['loads'][level]
        p=e.predict(models,g,d,r['pattern'],n)
        print(p['pred']['mixed-N'],flush=True)
        ref=e.simulate(g,d,r['pattern'],n,r['seeds'][0])
        print(ref,flush=True)
        (e.HERE/f'jakarta-{level}.json').write_text(json.dumps(dict(pred=p['pred'],ref=ref,graph=g.digest)))
