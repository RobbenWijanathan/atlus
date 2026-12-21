"""Store context and road paths compactly for a network-independent demo."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
samples={}
for meta in json.loads((root/'samples/index.json').read_text()):
    k=meta['key']
    c=json.loads((root/'samples'/(k+'.json')).read_text())
    assert c['summary']==meta
    c['back']=''.join('M'+'L'.join(f'{x} {y}' for x,y in line) for line in c.pop('context'))
    c['place']=meta['title']
    c['title']=c['place'].split(',')[0]
    samples[k]=c
(root/'samples.js').write_text('const samples='+json.dumps(samples,separators=(',',':')).replace('</','<\\/')+';')
print(len(samples))
