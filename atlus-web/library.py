"""Bundle local C1 examples for instant comparison even when the worker is offline."""
import engine as e
import json

def shape(g):
    return dict(nodes=len(g.nodes),roads=[[[round(x,2),round(y,2)] for x,y in r.points] for r in g.roads])

def build():
    cases=e.read(e.HERE/'replay.json')['cases']
    banks={p.parent.name+'-'+p.name[0]:e.np.load(p/'assessment.npz')['values'] for p in e.GROUP.glob('*/*-71')}
    assert set(banks)=={a+'-'+k for a in ('mixed','real','synthetic') for k in 'NGCT'}
    library={}
    for i,(k,arcs,n,pattern) in enumerate(cases):
        if not 100<=arcs<=2500 or n>250:continue
        row=e.PLAN[k]
        g,d=e.network(row)
        title=(row['city'].split('__')[0].replace('_',' ').title() if 'city' in row else
               row['design']['family'].title()+' '+str(row['design']['side'])+' × '+str(row['design']['side']))
        card=dict(key=k,title=title,area=d.km2,kind=row['kind'],pattern=pattern,**shape(g),runs={})
        for j,lv in enumerate((0,4)):
            t=e.read(e.C1/'labels'/k/(str(j)+'.json'))
            assert t['graph']==g.digest and t['offered']==row['loads'][lv] and t['pattern']==pattern and t['seed']==row['seeds'][0]
            assert all(a[i*2+j,1]==lv for a in banks.values())
            card['runs'][lv]=dict(pred={tag:a[i*2+j,4:].tolist() for tag,a in banks.items()},
                ref=dict(service=t['points'],completion=t['completion'],offered=t['offered'],seed=t['seed'],seconds=t['seconds'],counts=t['counts']))
        library[k]=card
    print(len(library),len({r['title'] for r in library.values() if r['kind']=='crop'}))
    (e.HERE/'library.js').write_text('const library='+json.dumps(library,ensure_ascii=True,separators=(',',':'))+';')
if __name__=='__main__':build()
