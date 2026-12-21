"""Resume heavy comparisons for the qualified real menu without changing light runs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import engine as e
import catalog

folder = e.HERE / 'samples'

@lru_cache(None)
def models():
    e.score.torch.set_num_threads(1)
    return e.load()

def run(meta):
    key = meta['key']
    path = folder / (key + '.json')
    card = e.read(path)
    assert card['summary'] == meta
    if '4' in card['runs']:
        return
    row = catalog.scenario(key, meta['km'])
    g,d = catalog.network(row)
    assert g.digest == meta['graph']
    n = row['loads'][4]
    pred = e.predict(models(),g,d,row['pattern'],n)['pred']
    ref = e.simulate(g,d,row['pattern'],n,row['seeds'][0])
    assert sum(ref['counts'].values()) == n and len(pred)==12
    card['runs']['4'] = dict(pred=pred,ref=ref,graph=g.digest)
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(card,separators=(',',':'),allow_nan=False))
    temp.replace(path)

if __name__ == '__main__':
    errors = {}
    records = e.read(folder/'index.json')
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(run,r):r['key'] for r in records}
        for i,job in enumerate(as_completed(jobs),1):
            try:
                job.result()
            except Exception as exc:
                errors[jobs[job]] = str(exc)
                print(jobs[job],exc,flush=True)
            if i%10==0:
                print(i,len(errors),'failures',flush=True)
    print('Completed',len(records)-len(errors),'of',len(records),errors,flush=True)
    if errors:
        raise SystemExit(1)
