from xml.etree import ElementTree as ET
import numpy as np
import pytest
from atlus.simulation.phase6c_evaluate import summarize,compare,MODELS
from atlus.simulation.phase6c_diagnosis import chains,decompose
from atlus.simulation.phase6c_run import index


def test_magnitude_and_abstention():
    x=summarize([[.5,-3],[.5,-3]],.5)
    assert x['eligible']==1 and x['eligible_decided']==0 and x['regret']==.5
    assert x['decline']==1 and x['recommended_decline']==0
    y=summarize([[2,0],[-.1,0]],1.)
    assert not y['eligible']
    assert summarize([[-2,0],[-3,0]],-1)['eligible_right']==1
    with pytest.raises(ValueError):
        summarize([[1,1]],1)


def test_group_weight():
    rows=[]
    for base,n,error in [('a',1,1.),('b',3,3.)]:
        for _ in range(n):
            for load in (125,2000):
                metrics={}
                for m in MODELS:
                    v=error if m=='BG' else error+.5
                    metrics[m]=summarize([[0.,0.],[0.,0.]],v)
                    if m in ('BT','BG'):
                        metrics[m].update(service=v,completion=0.)
                rows.append(dict(base=base,load=load,metrics=metrics))
    stats=compare(rows)
    assert stats['models']['BG']['error']['value']==2.
    assert stats['models']['BG']['accuracy']['value'] is None
    assert stats['gains']['BT']['ci']==[.5,.5]
    assert stats['superiority']


def test_decompose():
    drop=decompose(np.array([[50.,100.],[20.,40.]]))
    assert drop['completion_term']==pytest.approx(30.)
    assert drop['utility_term']==pytest.approx(0.)
    drop=decompose(np.array([[50.,100.],[20.,100.]]))
    assert drop['utility_term']==pytest.approx(30.)


def test_adjacent_cycle():
    vs=ET.fromstring('<t><v id="a" leaderID="b" leaderGap="2.5"/><v id="b" leaderID="a" leaderGap="7.6"/><v id="c" leaderID="a" leaderGap="2.8"/><v id="d" leaderID=""/></t>')
    assert chains(vs,3)['feeding']==0
    assert chains(vs,10)['feeding']==3
    assert chains(vs,10)['cycles'][0]['size']==2


def test_reject_partial():
    with pytest.raises(ValueError,match='Incomplete'):
        index([],{})


def test_exact_request_match():
    rows=[]
    groups={str(i):dict(parent={'2000':[1,2]}) for i in range(100)}
    for g in groups:
        for role in ('parent','child'):
            for load in (125,2000):
                for seed in (1,2):
                    d=str(len(rows))
                    rows.append(dict(job=dict(group=g,role=role,load=load,seed=seed,digest=d),
                                event={'key':d,'125':seed,'2000':seed}))
    assert len(index(rows,groups))==800
    rows[-1]['event']['125']=-1
    with pytest.raises(ValueError,match='Demand mismatch'):
        index(rows,groups)
