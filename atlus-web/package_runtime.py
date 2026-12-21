"""Maintainers only. Export the 12 inference bundles and menu graphs, never training outputs."""
import gzip
import hashlib
import json
import shutil
import engine as e
import catalog
from library import shape

def export():
    dest=e.HERE/'runtime'
    (dest/'graphs').mkdir(parents=True,exist_ok=True)
    models=e.load()
    assert len(models)==12
    for tag in models:
        arm,kind=tag.split('-')
        folder=e.GROUP/arm/(kind+'-71')/'inference'
        output=dest/'models'/tag
        output.mkdir(parents=True,exist_ok=True)
        for name in ('model.json', 'tree.cbm' if kind=='T' else 'weights.pt'):
            shutil.copyfile(folder/name,output/name)
    index={}
    for name in ('library','samples'):
        cards=json.loads((e.HERE/(name+'.js')).read_text(encoding='utf8').split('=',1)[1].strip()[:-1])
        for k,c in cards.items():
            if c['kind']=='crop':
                row=e.PLAN[k]
                g,domain=e.network(row)
            elif c['kind']=='catalog':
                row=catalog.scenario(k,c['km'])
                g,domain=catalog.network(row)
                assert g.digest==c['graph']
            else:
                continue
            assert shape(g)['roads']==c['roads']
            assert domain.polygon.equals(catalog.Domain.square(row['km']).polygon) and domain.anchor==(0.,0.)
            for level,run in c['runs'].items():
                assert run['ref']['seed']==row['seeds'][0] and run['ref']['offered']==row['loads'][int(level)]
            data=gzip.compress(json.dumps(g,default=vars,allow_nan=False,separators=(',',':')).encode(),compresslevel=6,mtime=0)
            sha=hashlib.sha256(data).hexdigest()
            (dest/'graphs'/(k+'.json.gz')).write_bytes(data)
            index[k]=dict(id=k,kind=c['kind'],km=row['km'],pattern=row['pattern'],loads=row['loads'],seeds=[row['seeds'][0]],sha=sha)
            if len(index)%30==0:print(len(index),flush=True)
    assert len(index)==168
    (dest/'maps.json').write_text(json.dumps(index,indent=2)+'\n')
    print('Exported',len(index),'graphs and',len(models),'scorers')

if __name__=='__main__':
    export()
