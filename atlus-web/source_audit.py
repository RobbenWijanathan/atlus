"""Check the real-map menu against actual fit panels, and check stored trip totals."""
import csv
import json
import math
from pathlib import Path

web = Path(__file__).resolve().parent
from workspace import ROOT
base = ROOT / 'atlus-surrogate'
root = base / 'dataset/outputs/c1'
plan = {r['id']: r for r in json.loads((root / 'plan.json').read_bytes())}
with (base / 'dataset/reports/mobility_data_pilot/r4_sources.csv').open(encoding='utf-8-sig') as f:
    sources = {r['city']: r for r in csv.DictReader(f)}

def read_bank(name):
    return json.loads((web / (name + '.js')).read_text(encoding='utf-8').split('=', 1)[1].strip().rstrip(';'))

districts = {k:v for k,v in read_bank('library').items() if v['kind']=='crop'}
assert districts.keys() == read_bank('context').keys()
samples = read_bank('samples')
cities = {plan[k]['city'] for k in districts} | samples.keys()
groups = {plan[k]['group'] for k in districts} | {sources[k]['r4_group'] for k in samples}
assert all(plan[k]['split'] in ('val','validation') for k in districts)
assert all(sources[k]['role']=='development' and sources[k]['quarantine_group']=='0' for k in samples)
assert not {sources[k]['r4_group'] for k in samples} & {r['group'] for r in plan.values() if 'city' in r}
tasks = list(root.glob('ann/restored/fit-*/study/group/*/*/task.json'))
assert len([p for p in tasks if 'fit-200' in p.parts])==12
for path in tasks:
    task = json.loads(path.read_bytes())
    panel = json.loads((base / task['panel'] / 'panel.json').read_bytes())
    train = [r for r in panel['records'] if r['split']=='train']
    assert len(train)==task['train']
    for r in train:
        assert r['id'] not in districts and r['group'] not in groups
        assert plan[r['id']].get('city') not in cities

variants = next(iter(districts.values()))['runs']['0']['pred'].keys()
assert len(variants)==12
total = 0
for k,card in (districts | samples).items():
    assert set(card['runs'])=={'0','4'}, k
    for level, run in card['runs'].items():
        if k in samples and level=='4':
            assert run['graph']==card['graph']==card['summary']['graph'], k
            assert run['ref']['seed']==card['runs']['0']['ref']['seed'], k
            assert run['ref']['offered']==16*card['runs']['0']['ref']['offered'], k
        assert run['pred'].keys()==variants
        assert all(len(pair)==2 and all(map(math.isfinite,pair)) for pair in run['pred'].values())
        ref = run['ref']
        assert 0<=ref['service']<=100, k
        assert sum(ref['counts'].values())==ref['offered'], k
        assert math.isclose(ref['completion'],100*ref['counts'].get('arrived',0)/ref['offered'],abs_tol=1e-6), k
        total += 1
print(len(districts),'districts,',len(samples),'catalog samples,',len(cities),'cities,',total,'recorded scenarios.')
print('No training ID, group or city overlap across',len(tasks),'fit tasks. Trip totals and prediction coverage passed.')
