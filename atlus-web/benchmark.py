"""Export validation errors. Never read confirmation records or fit a model."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import numpy as np

web = Path(__file__).resolve().parent
from workspace import ROOT
base = ROOT / 'atlus-surrogate'
root = base / 'dataset/outputs/c1'
group = root / 'ann/restored/fit-200/study/group'

def read(path):
    return json.loads(path.read_bytes())

def checked(path, digest):
    assert sha256(path.read_bytes()).hexdigest()==digest
    return path

def build():
    tasks = {arm+'-'+m: group/arm/(m+'-71') for arm in ('mixed','real','synthetic') for m in 'NGCT'}
    banks = {}
    task = read(tasks['mixed-N']/'task.json')
    panel = read(checked(base/task['evaluation']/'panel.json',task['evaluation_sha']))
    for name,folder in tasks.items():
        assert read(folder/'task.json')['evaluation_sha']==task['evaluation_sha']
        values = np.load(checked(folder/'assessment.npz',read(folder/'result.json')['bank']))['values']
        banks[name] = {(int(i),int(level)):(s,p) for i,level,s,_,p,_ in values}
    output = {}
    for j,level in enumerate((0,4)):
        groups = defaultdict(lambda:defaultdict(list))
        errors = defaultdict(list)
        for i,r in enumerate(panel['records']):
            if r['split']!='validation' or r['kind'] not in ('crop','full'):
                continue
            k = r['id']
            refs = [read(root/'labels'/k/f'{n}.json')['points'] for n in (j,j+2)]
            target = mean(refs)
            for name,bank in banks.items():
                s,p = bank[i,level]
                assert abs(s-target)<1e-5
                # One observation per real map, using the same first repeat as the app.
                errors[name].append(abs(float(p)-refs[0]))
                groups[name][r['group']].append(abs(float(p)-target))
            prior = panel['anchor']['values'][k][0]
            groups['routing'][r['group']].append(abs(prior-target))
        assert all(len(x)==89 for x in errors.values())
        mae = {name:mean(map(mean,by_group.values())) for name,by_group in groups.items()}
        output[level] = dict(errors=errors,mae=mae)
        print(level, {name:round(x,2) for name,x in mae.items() if name.startswith('mixed') or name=='routing'})
    return output

if __name__=='__main__':
    (web/'benchmark.js').write_text('const benchmark='+json.dumps(build(),separators=(',',':'),allow_nan=False)+';')
