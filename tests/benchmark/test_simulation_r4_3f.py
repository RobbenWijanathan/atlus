from collections import Counter
from statistics import mean
import pytest
import numpy as np
from atlus.simulation.r4_3f import slots,pair,jobs
from atlus.simulation.r4_3f_release import local_targets,weights,error
from atlus.simulation.r4_3f_analysis import condition_reference,uncertainty


def test_schedule():
    rows = list(slots())
    assert len(rows)==36 and len({r['seed'] for r in rows})==36
    assert Counter(r['split'] for r in rows)=={'train':27,'validation':9}
    assert sum(len(list(jobs(r)))*2 for r in rows)==432
    assert sum(n*2 for r in rows for n,_ in jobs(r))==882000
    assert len({seed for r in rows for _,seed in jobs(r)})==72
    for split,count in [('train',3),('validation',1)]:
        counts = Counter((r['family'],r['edit']) for r in rows if r['split']==split)
        assert len(counts)==9 and set(counts.values())=={count}


@pytest.mark.parametrize('r',list(slots())[:9])
def test_restored_links_only(r):
    a,b = pair(r)
    assert a.nodes==b.nodes
    def roads(g):
        return {(arc.u,arc.v) for arc in g.arcs}
    assert roads(a)<roads(b)
    added = roads(b)-roads(a)
    assert all((v,u) in added for u,v in added)
    assert len(added)>2 if r['edit']=='crossings' else len(added)==2


def test_local_cancellation_and_boundaries():
    refs = [(i,0,0,0,0,x,y) for i,(x,y) in enumerate([(-500,-500),(500,500),(499,499)])]
    a = refs,np.array([20.,10.,60.])
    b = refs,np.array([20.,40.,30.])
    cells = local_targets(a,b,1.)
    assert cells[0].tolist()==[1,20,20,0,0]
    assert cells[15].tolist()==[2,70,70,30,30]
    assert not cells[1:15].any()
    with pytest.raises(ValueError):
        local_targets(a,(refs[::-1],b[1]),1.)
    with pytest.raises(ValueError):
        local_targets(a,b,.5)


def test_cluster_weights_and_uncertainty():
    data = [dict(group=g,base=g[0]) for g in ['a1','a1','a2','b1']]
    weights(data)
    assert [r['weight'] for r in data]==[.125,.125,.25,.5]
    assert error([2])=='' and error([2,4])==1.
    assert uncertainty([1,2,3])['mean']==mean([1,2,3])


def test_reference_holds_out_entire_base():
    data = [dict(pair=i,base=b,rule='PFA',offered=n,workload='inbound',parent=i,child=i)
            for i,(b,n) in enumerate([('a',125),('a',2000),('b',125),('c',125)])]
    refs = condition_reference(data,[90,80,30,10])
    assert refs[0]==(20,False) and refs[1]==(20,True)
    assert refs[3]==(60,False)
