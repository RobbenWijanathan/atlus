import engine as e
import spatial as s
import json,sys
import shapely as sh
base=dict(nodes=145,degree=2.9,centers=1,density=55,rings=2,radial=60,axes=10,warp=85,
          branches=40,direction=3,seed=73412,km=2.5)
cases=[{},dict(centers=4,rings=0,density=90),dict(rings=0,degree=2.2,branches=95),
       dict(reference='aachen__germany',degree=2.75,density=85,axes=6,rings=0,radial=0,branches=37),
       dict(axes=98,warp=5,rings=0,degree=3.5),dict(direction=30,rings=3)]
def generate(spec):
    row=s.scenario(spec)
    g,d=e.network(row)
    assert len(g.nodes)==spec['nodes']
    assert sh.is_simple(sh.multilinestrings([r.points for r in g.roads]))
    assert len(g.roads)==max(round(len(g.nodes)*spec['degree']/2),len(g.nodes)-1+spec['rings'])
    return row,g,d
if __name__=='__main__':
    if '--sweep' in sys.argv:
        for i in range(100):
            spec=dict(base,nodes=[50,110,213,400][i%4],seed=i,rings=(i//4)%4,centers=i%5+1,warp=i%2*100,
                density=(i%3)*50,degree=2+(i%5)*.5,direction=(i%8)*10)
            row,g,d=generate(spec)
        print('100 passed')
    elif "--profiles" not in sys.argv:
        models=e.load()
        results=[]
        for changes in cases:
            spec={**base,**changes}
            row,g,d=generate(spec)
            assert g.digest==generate(spec)[1].digest
            a=e.predict(models,g,d,'distributed',125)
            b=e.simulate(g,d,'distributed',125,row['seeds'][0])
            results.append(dict(spec=spec,stats=row['info'],scores=a,ref=b))
            print(changes,g.digest[:8],row['info']['hist'],b['service'],flush=True)
            (e.HERE/'spatial-results.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__' and '--profiles' in sys.argv:
    gaps=[]
    for key,ref in s.PROFILES.items():
        spec=dict(base,reference=key,degree=round(ref['degree'],2),density=85,axes=round(ref['alignment']*100),
                  rings=0,radial=0,branches=min(100,round(400*ref['hist'][0])))
        row,g,d=generate(spec)
        gaps.append(sum(abs(v/len(g.nodes)-t) for v,t in zip(row['info']['hist'],ref['hist']))/2)
    print('Profiles',len(gaps),'median degree-distribution distance',e.np.median(gaps),'max',max(gaps))
