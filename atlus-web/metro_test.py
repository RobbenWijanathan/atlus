import engine as e
import metro
import json, sys
from spatial_test import base
def layout(count=3,number=73412,structure='mesh',links=2):
    blocks=[dict(base,nodes=76,seed=number+100*(i+1),rings=[2,0,1,0,3,1][i],degree=[3.05,2.3,3.4][i%3],
                 axes=[15,25,92][i%3],branches=[25,85,35][i%3]) for i in range(count)]
    return dict(regions=blocks,seed=number,km=2.5,structure=structure,links=links)

def build(spec):
    row=metro.scenario(spec)
    g,d=e.network(row)
    assert len(g.nodes)==sum(r['nodes'] for r in spec['regions'])+32*(spec['structure']=='belt')
    assert len(row['info']['connectors'])>=len(spec['regions'])-1
    return row,g,d
if __name__=='__main__':
    def parts(spec):
        row,g,_=build(spec)
        pieces=defaultdict(set)
        for i,a in enumerate(g.arcs):
            pieces[row['info']['regions'][a.road]].add((g.nodes[a.u],g.nodes[a.v]))
        return pieces,row['seeds']
    from collections import defaultdict
    example=layout()
    before,bank=parts(example)
    example['regions'][1].update(rings=3,seed=9000,nodes=92,direction=35)
    after,repeat=parts(example)
    assert bank==repeat and before[1]!=after[1]
    assert all(before[k]==after[k] for k in (-1,0,2))
    print('Unedited regions, links and trip seed unchanged',flush=True)
    if '--sweep' in sys.argv:
        for i in range(100):
            spec=layout(2+i%5,i,['tree','mesh','belt'][i%3],1+i%4)
            for j,r in enumerate(spec['regions']):
                r.update(nodes=[56,76,100][(i+j)%3],rings=(i+j)%4,centers=1+(i+j)%5,direction=(7*i)%71)
            try:build(spec)
            except Exception as exc:print(i,repr(exc),flush=True);raise
        print('100 passed')
    else:
        models=e.load()
        results=[]
        for style in ['mesh','tree','belt','repeated']:
            spec=layout(structure='mesh' if style=='repeated' else style)
            if style=='repeated':
                for r in spec['regions']:r.update(rings=3)
            row,g,d=build(spec)
            assert build(spec)[1].digest==g.digest
            pred=e.predict(models,g,d,'distributed',125)
            ref=e.simulate(g,d,'distributed',125,row['seeds'][0])
            print(style,len(g.nodes),len(row['info']['connectors']),ref['service'],flush=True)
            results.append(dict(style=style,spec=spec,ref=ref,pred=pred))
        (e.HERE/'metro-results.json').write_text(json.dumps(results,indent=2))
