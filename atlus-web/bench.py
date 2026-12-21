import engine as e
import json,sys,time,os
from time import perf_counter as clock
if '--limited' in sys.argv and os.name=='nt':
    import ctypes
    assert ctypes.windll.kernel32.SetProcessAffinityMask(-1,5)
models=e.load()
runs=[]
for name,row in [
    ('organic',e.generate('organic',11,2.5,73412)),
    ('Yerevan',e.PLAN['yerevan__armenia-2-0']),
    ('Artificial',e.PLAN['s00-1-validation-005']),
    ('small',e.generate('grid',6,1,22471)),
    ('radial',e.generate('radial',19,4,42472)),
    ('large',e.generate('mixed',25,5,26513)),
    ('Tunis',e.PLAN['tunis__tunisia-0-2']),
    ('Sofia',e.PLAN['sofia__bulgaria-2-0']),
    ('hierarchy',e.generate('hierarchy',14,3,26236))]:
    start=clock()
    g,d=e.network(row)
    build=clock()-start
    for index,level in enumerate([0,4]):
        n=row['loads'][level]
        p=row.get('pattern','distributed')
        a=e.predict(models,g,d,p,n)
        b=e.simulate(g,d,p,n,row['seeds'][0])
        print(name,n,round(a['total'],3),round(b['total'],3),b['service'],flush=True)
        if 'id' in row:
            trial=e.read(e.C1/'labels'/row['id']/(str(index)+'.json'))
            e.np.testing.assert_allclose([b['service'],b['completion']],[trial['points'],trial['completion']],atol=1e-6)
            cases=e.read(e.HERE/'replay.json')['cases']
            i=[c[0] for c in cases].index(row['id'])*2+index
            for tag,pred in a['pred'].items():
                arm,k=tag.split('-')
                ref=e.np.load(e.GROUP/arm/(k+'-71')/'assessment.npz')['values'][i]
                assert ref[1]==level
                e.np.testing.assert_allclose(pred,ref[4:],atol=.001,rtol=.0001)
        runs.append(dict(name=name,build=build,level=level,arcs=len(g.arcs),pattern=p,ref=b,**a))
        if sys.platform=='linux':
            runs[-1]['peak_bytes']=int(e.Path('/sys/fs/cgroup/memory.peak').read_text())
        (e.HERE/('limited.json' if '--limited' in sys.argv else 'bench.json')).write_text(json.dumps(runs,indent=2))
