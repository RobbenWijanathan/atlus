"""Run inside the Live container after startup, with no other comparison running."""
import json
import math
from pathlib import Path
import time
from urllib.request import Request, urlopen

import engine as e
from library import shape

URL = 'http://127.0.0.1:8765'

def request(path, spec=None):
    data = json.dumps(spec).encode() if spec else None
    req = Request(URL+path, data=data, headers={'Origin':URL,'Content-Type':'application/json'})
    with urlopen(req, timeout=20) as response:
        return json.load(response)

def run(spec):
    job = request('/start',spec)
    deadline = time.monotonic()+300
    while time.monotonic()<deadline:
        state = request('/status')
        assert state['id']==job['id'], 'Another job replaced the check'
        if state.get('error'):
            raise RuntimeError(state['error'])
        if state.get('done'):
            assert len(state['pred'])==12
            assert all(0<=s<=c<=100 for s,c in state['pred'].values())
            assert sum(state['ref']['counts'].values())==state['offered']
            return state
        time.sleep(.3)
    raise TimeoutError('Live job did not finish')

def cards(name):
    return json.loads(Path(name+'.js').read_text(encoding='utf8').split('=',1)[1].strip()[:-1])

if __name__=='__main__':
    assert e.PACKAGED, 'Run docker compose exec web python check_live.py'
    maps = {k:v for k,v in cards('library').items() if v['kind']=='crop'}
    maps.update(cards('samples'))
    assert len(maps)==168 and maps.keys()==e.PLAN.keys()
    for k,c in maps.items():
        row=e.PLAN[k]
        g,d=e.network(row)
        assert shape(g)['roads']==c['roads'] and math.isclose(d.km2,c['area']),k
        for level in ('0','4'):
            ref=c['runs'][level]['ref']
            assert (row['pattern'],row['loads'][int(level)],row['seeds'][0])==(c['pattern'],ref['offered'],ref['seed']), k
    print('Verified all 168 map geometries and 336 scenarios')
    for key in ('jakarta__indonesia','yerevan__armenia-2-0'):
        c=maps[key]
        state=run(dict(key=key,level=0,pattern=c['pattern']))
        saved=c['runs']['0']
        assert saved['pred'].keys()==state['pred'].keys()
        for tag,pair in state['pred'].items():
            assert max(abs(a-b) for a,b in zip(pair,saved['pred'][tag]))<.001,(key,tag)
        for metric in ('service','completion'):
            assert abs(state['ref'][metric]-saved['ref'][metric])<.001,(key,metric)
        print(key,'matched all 12 predictions and SUMO')
    spec=dict(key='new',generator='city',seed=83126,pattern='inbound',level=0,km=2.5,
              terrain='River',streets='Mixed',centers=3,density=2,rings=1,bridges=2,
              connectivity=50,direction=0)
    preview=request('/preview',spec)
    state=run(spec)
    assert preview['roads']==request('/shape')['roads']
    print('Generated a new network and ran 12 models and SUMO:',state['ref']['service'])

    spec=dict(key='new',generator='grown',seed=73412,pattern='distributed',level=0)
    preview=request('/preview',spec)
    state=run(spec)
    assert preview['roads']==request('/shape')['roads']
    print('Street growth passed with all 12 models and SUMO',state['ref']['service'])
