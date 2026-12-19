from collections import Counter
import os
import numpy as np
import pytest
from atlus.simulation import r4_2b as lab
from atlus.simulation.r4_2b_analysis import contrast, adjust, analyze, radius_analysis
from atlus.simulation.r4_2b_radius import jobs
from atlus.simulation.r4_demand import snap
from atlus.simulation.r4_verify import replay


def test_design_balance_and_grouping():
    experiments = list(lab.plan())
    assert len({lab.digest(r) for r in experiments})==len(experiments)==608
    assert len(jobs())==48
    assert set(Counter(r['seed'] for r in experiments).values())=={76}
    assert len(lab.layout(2.5,5).roads)==40
    assert len(lab.layout(2.5,5,True).roads)==39
    np.testing.assert_allclose([r.length for r in lab.layout(5.,9).roads],593.75)
    assert set(lab.layout(2.5,5).nodes)<=set(lab.layout(5.,9).nodes)


def test_common_corridor_exposure_and_equivalent_radii():
    for seed in lab.SEEDS:
        offers = lab.sample(lab.Domain.square(5.),'inbound',seed,500)
        matched = lab.matched(offers,5.,False)
        assert min(matched.metres)>0
        assert np.array_equal(matched.scheduled,offers.scheduled)
        for side in [5,9]:
            g = lab.layout(5.,side)
            assert snap(g,matched.xy,1)[2].max()<1e-6
        small = lab.sample(lab.Domain.square(2.5),'inbound',seed,125)
        ref = lab.matched(small,2.5,True)
        for removed in (True,False):
            g = lab.layout(2.5,5,removed)
            assert snap(g,ref.xy,1)[2].max()<1e-6
            for a,b in zip(snap(g,small.xy,500),snap(g,small.xy,1000)):
                np.testing.assert_array_equal(a,b)
        for a,b in zip(snap(lab.layout(2.5,9),small.xy,250),snap(lab.layout(2.5,9),small.xy,500)):
            np.testing.assert_array_equal(a,b)


def test_statistics_and_family_corrections():
    z = np.zeros(8)
    positive = contrast('a',z,z+1,'edit')
    zero = contrast('b',z,z,'edit')
    adjust([zero,positive])
    assert positive['flip_p']==2/256 and positive['holm']==4/256
    assert positive['lower']==positive['upper']==1
    assert zero['holm']==1
    with pytest.raises(ValueError):
        contrast('missing',z[:7],z[:7])


def test_aggregation_on_constructed_effects(tmp_path,monkeypatch):
    from atlus.simulation import r4_2b_analysis as evidence
    monkeypatch.setattr(evidence,'REPORT',tmp_path)
    def synthetic(row,points):
        return dict(**row,points=points,prefix125=points,no_walk=points,u3=points,u5=points,coverage=1)
    cases = [synthetic(j,j['side']+j['removed']*(1 if j['policy'][0]=='S' else -1))
             for j in lab.plan()]
    data = {r['name']:r for r in analyze(cases)}
    assert data['growth_area']['delta']==4
    assert data['edit_priority_area_500_points']['delta']==-1
    assert data['edit_signals_area_500_points']['delta']==1
    assert data['edit_all_survivor_0_points']['delta']==0
    groups = [synthetic(j,j['radius'] if j['family']=='mesh' else 0) for j in jobs()]
    rank = {r['name']:r for r in radius_analysis(groups)}
    assert rank['interaction_points']['delta']==250


@pytest.mark.skipif('SUMO_HOME' not in os.environ,reason='SUMO required')
def test_real_matched_roundtrip(tmp_path,monkeypatch):
    monkeypatch.setattr(lab,'ROOT',tmp_path)
    job = next(lab.plan())
    result = lab.execute(job)
    assert result==lab.execute(job)
    _,values,loss = replay(tmp_path,{k:str(v) for k,v in result.items()})
    assert len(values)==125 and loss['walk_loss']==0 and result['routed']==125
    assert len(list(tmp_path.glob('*.zip')))==1
