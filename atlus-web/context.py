"""Use the same local metric coordinates and crop centers as the scored roads."""
import engine as e
from catalog import catalog
import json
import numpy as np
from pyproj import Transformer
library=json.loads((e.HERE/'library.js').read_text()[14:-1])
def background(k):
    r=e.PLAN[k]
    file=e.C1/'sources'/(r['city']+'.npz')
    assert e.graphs.d.sha(file)==r['source']
    lon,lat=e.read(file.with_suffix('.json'))['source']['center']
    tx=Transformer.from_crs(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m','EPSG:4326',always_xy=True)
    with np.load(file) as z:xy=z['xy']-r['center']
    box=np.abs(xy).max(axis=(1,2))
    half=r['km']*500
    nearby=xy[(box>half)&(box<half*2.5)]
    path=''.join(f'M{x} {y}L{u} {v}' for ((x,y),(u,v)) in np.rint(nearby).astype(int).tolist())
    return dict(back=path,km=r['km'],center=tx.transform(*r['center']),place=catalog[r['city']]['City'])
cards={k:background(k) for k,v in library.items() if v['kind']=='crop'}
(e.HERE/'context.js').write_text('const vicinity='+json.dumps(cards,separators=(',',':'))+';')
print(len(cards))
