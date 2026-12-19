import numpy as np
import pytest

from atlus.simulation.r4_3b import design, SEEDS, PATTERNS, schedule, ROOT
from atlus.simulation.r4_3b_analysis import (bracket,interpolate,transfer,aggregate,
    summarize_transfer,eligible,edits,screen)
from atlus.simulation.r4_p3_data import master,verify
from atlus.simulation.r4_demand import sample,Domain
from atlus.simulation.r4_3b_calibration import calibration,paired_stream


def test_fixed_parent_schedule():
    parent = Domain.square(2.5)
    assert calibration(parent,'inbound').tested_width
    assert not calibration(Domain.square(20),'inbound').tested_width
    assert calibration(parent,'cross').loads==(125,1000,2000,4000)
    assert calibration(parent,'inbound',priority_extension=True).loads[-2:]==(3000,4000)
    with pytest.raises(ValueError):
        calibration(parent,'cross',priority_extension=True)
    stream = list(paired_stream(parent,'inbound',49001))
    assert [n for n,_ in stream]==[125,1000,1250,1500,1750,2000]
    for n,offers in stream:
        np.testing.assert_array_equal(offers.xy,stream[-1][1].xy[:n])
        assert not offers.xy.flags.writeable


def test_plan():
    rows = design()
    assert len({r['key'] for r in rows})==len(rows)==616
    assert sum(r['offered'] for r in rows)==970000
    assert len(list(schedule()))==28
    assert set(r['seed'] for r in rows)==set(SEEDS)


@pytest.mark.parametrize('w',PATTERNS)
def test_workload_archive_replay(w):
    case = next(r for r in design() if r['name']=='base' and r['rule']=='spaced'
                and r['offered']==(2000 if w=='inbound' else 4000) and r['workload']==w)
    if not (ROOT/(case['key']+'.zip')).exists():
        pytest.skip('Requires local Phase 3B archive')
    assert verify(case,4000)['key']==case['key']


@pytest.mark.parametrize('w',PATTERNS)
def test_prefix_and_scale(w):
    long = master(5.,49001,w,4000)
    short = sample(Domain.square(2.5),w,49001,2000)
    np.testing.assert_array_equal(long.xy[:2000],2*short.xy)
    for field in ('scheduled','speeds','strata'):
        np.testing.assert_array_equal(getattr(long,field)[:2000],getattr(short,field))


def test_crossing_and_no_extrapolation():
    a = dict(offered=125,loss=0,pending=0)
    b = dict(offered=1000,loss=10,pending=0)
    c = dict(offered=2000,loss=2,pending=0)
    assert bracket([a,b,c])==(125,1000)
    assert bracket([a,c])==(2000,None)
    assert bracket([dict(a,pending=.1)])==(0,125)
    assert interpolate([a,b],'offered',124) is None
    assert interpolate([a,b],'offered',1001) is None
    assert interpolate([a,b],'offered',562.5)==5
    with pytest.raises(ValueError):
        interpolate([a,a],'offered',125)


def test_transfer_and_pair_balance():
    data = {}
    for r in design():
        n = r['offered']
        k = r['name'],r['rule'],r['workload'],r['seed'],n
        data[k] = dict(offered=n,loss=n/100,pending=0,backlog_share=0,area_rate=n/r['km']**2,
                       lane_rate=n/r['km'],pressure=n,points=50,prefix_vehicle=50,
                       vehicle_points=50,prefix_area=50,access=1,reach_given_access=1,
                       finish_given_route=1,walk_loss=0,direct_km=n)
    curves = aggregate(data,SEEDS)
    results = screen(curves,[curves]*4,[curves]*4,{})
    assert all(r['stable'] and r['upper']==1000 for r in results)
    trials = [r for seed in (0,*SEEDS) for r in transfer(curves,seed)]
    assert len(trials)==480
    metrics = summarize_transfer(trials)
    assert metrics[0]['total']==96 and metrics[0]['mae']==0
    assert not eligible(metrics,'pressure')
    assert all(x['mean']==0 for x in edits(data))
    data['infill','PFA','inbound',49001,4000]['direct_km']+=1
    with pytest.raises(ValueError):
        edits(data)
