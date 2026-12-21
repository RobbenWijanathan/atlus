import engine as e
import csv, json, collections
from time import perf_counter
np=e.np
models=e.load()
panel=next((e.C1/'ann/panels').glob('*restored-200-study-group'))
doc=e.read(panel/'panel.json')
rows=doc['records']
plan={r['id']:r for r in e.read(e.C1/'plan.json') if r['split'] in ('train','validation')}
print(collections.Counter((r['split'],r['kind']) for r in plan.values()),flush=True)
catalog=list(csv.DictReader((e.ROOT/'atlus-pre-c2/dataset/city_catalog.csv').open(encoding='utf-8-sig')))
cities={r['city'] for r in plan.values() if 'city' in r}
print('cities',len(cities),cities,flush=True)
meta={k:e.read(p) for k in plan if (p:=e.graphs.paths(plan[k])[0]).exists()}
good={k for k,m in meta.items() if m['ok'] and m['row']==plan[k] and e.graphs.paths(plan[k])[1].is_file()}
with (e.HERE/'coverage.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f)
    w.writerow(['city_id','road_file','C1_development_graphs','with_trial_receipts','validation_graphs'])
    for r in catalog:
        ids=[k for k in good if plan[k].get('city')==r['city_id']]
        w.writerow([r['city_id'],(e.ROOT/'atlus-pre-c2/dataset'/r['graph_file']).exists(),len(ids),
                    sum((e.C1/'labels'/k/'0.json').exists() for k in ids),sum(plan[k]['split']=='validation' for k in ids)])
banks={}
for tag in models:
    arm,kind=tag.split('-')
    path=e.GROUP/arm/(kind+'-71')
    assert e.score.sha(path/'assessment.npz')==e.read(path/'result.json')['bank']
    assert e.read(path/'task.json')['evaluation_sha']==e.score.sha(panel/'panel.json')
    banks[tag]=np.load(path/'assessment.npz')['values']
errors={k:0 for k in models}
n=0
cases=[]
for i,row in enumerate(rows):
    if row['split']!='validation':continue
    k=row['id']
    r=plan[k]
    file=e.C1/'ann/cache'/doc['adapter']/(k+'.npz')
    assert e.score.sha(file)==row['sha']
    with np.load(file) as z:f=dict(z)
    x=np.array([e.score.context(r['area'],t[1],row['pattern']) for t in row['targets']])
    base=e.score.torch.tensor([doc['anchor']['values'][k]],dtype=e.score.torch.float32)/100
    for tag,m in models.items():
        a=banks[tag]
        ref=a[a[:,0]==i]
        np.testing.assert_array_equal(ref[:,1],[t[0] for t in row['targets']])
        pred=m.predict_prepared(x,f,base)
        errors[tag]=max(errors[tag],float(abs(pred-ref[:,4:]).max()))
        np.testing.assert_allclose(pred,ref[:,4:],atol=.001,rtol=.0001)
    n+=len(x)
    cases.append([k,meta[k]['arcs'],r['loads'][0],r['pattern']])
    if len(cases)%20==0:print(len(cases),errors,flush=True)
assert all(len(b)==n for b in banks.values())
result=dict(maps=len(cases),scenarios=n,max_abs_points=errors,cases=cases)
(e.HERE/'replay.json').write_text(json.dumps(result,indent=2))
print(n,errors)
