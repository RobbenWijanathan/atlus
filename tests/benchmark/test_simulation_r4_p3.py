import pytest
from atlus.simulation.r4_p3 import design, effective, policy, signal_ids
from atlus.simulation.r4_p3_analysis import estimate, holm, crossing
from atlus.simulation.r4_p3_data import group, measures


def test_design():
    rows = design()
    assert len(rows)==224
    assert len({r['key'] for r in rows})==214
    assert len({r['graph'] for r in rows})==8
    assert len({group(r['name']) for r in rows})==3
    assert group('base')==group('infill')==group('removal')==group('stretch')==group('growth')
    assert effective('infill','keep_flat')==effective('infill','spaced')
    assert effective('infill','SFA')!=effective('infill','S60')


def test_placements():
    assert [len(signal_ids(policy('infill',r))) for r in ('SFA','spaced300','spaced')]==[49,25,9]
    assert [len(signal_ids(policy('removal',r))) for r in ('SFA','keep_flat')]==[6,7]
    with pytest.raises(ValueError):
        policy('infill','keep_hierarchy')


def test_paired_statistics():
    rows = [estimate([i]*8) for i in (0,1,-1,2)]
    holm(rows)
    assert rows[0]['holm']==1
    assert rows[2]['low']==rows[2]['high']==-1
    assert rows[1]['holm']==4*2/256
    with pytest.raises(ValueError):
        estimate([1]*7)


def test_screen():
    ref = dict(loss=0,incomplete=0,offered=125)
    assert crossing([ref])=='>2000'
    assert crossing([ref,dict(ref,loss=10,offered=500)])==500
    assert crossing([dict(ref,incomplete=.1)])==125


def test_failures_stay_in_denominator():
    row = dict(arrival=90,scheduled=0,distance=1000,status='arrived',u4=80)
    rows = [row]*120+[dict(row,status=k,u4=0) for k in
                     ('unsnappable','coincident','no_path','not_inserted','unfinished')]
    x = measures(rows)
    assert x['points']==76.8 and x['prefix_vehicle']==96
    assert x['finish_given_route']==120/122
    with pytest.raises(ValueError):
        measures(rows[:-1])
