import numpy as np
import pytest
from atlus.simulation.phase6d_stats import Cities,flip,sensitivity
from atlus.simulation.phase6d_analyze import endpoint


def test_city_balance():
    c=Cities(['a','a','b'])
    np.testing.assert_allclose(c.w,[.25,.25,.5])
    np.testing.assert_allclose(c.boot.sum(1),1.)
    assert c.estimate([0,0,10])['mean']==5
    assert c.estimate([0,0,10])['ci']==[0,10]
    with pytest.raises(ValueError):
        c.estimate([1,2])


def test_unbiased_repeat_correction_matches_cross_products():
    c=Cities(['a','a','b'])
    x=np.array([[1.,5.,2.,6.],[5.,0.,0.,0.],[0.,9.,1.,1.]])
    p=np.array([2.,1.,1.])
    e=x-p[:,None]
    cross=np.mean([e[:,i]*e[:,j] for i in range(4) for j in range(4) if i!=j],0)
    r=c.residual(x,p)
    assert r['expected_mse']['mean']==pytest.approx(c.w@cross)
    assert r['single_mse']['mean']==pytest.approx(r['expected_mse']['mean']+c.w@x.var(1,ddof=1))
    v=c.variation(x)
    # Independent seeds across districts. Only same-district products must omit self-pairs.
    second=np.mean([x[:,i]*x[:,j] for i in range(4) for j in range(4) if i!=j],0)
    grand=sum(c.w[i]*c.w[j]*(second[i] if i==j else x[i].mean()*x[j].mean())
              for i in range(3) for j in range(3))
    assert v['between']==pytest.approx(c.w@second-grand)


def test_paired_transitions():
    c=Cities(['a','b'])
    a=np.array([[0.,1.,1.,0.],[1.,0.,0.,0.]])
    b=np.array([[1.,0.,1.,0.],[0.,0.,0.,0.]])
    f=flip(c,a,b)
    assert [f[x] for x in ('00','01','10','11')]==[4,1,2,1]
    assert f['absolute']['mean']==pytest.approx(3/8)
    assert f['shift']['mean']==pytest.approx(-1/8)
    assert sensitivity(c,a,a)['squared_mean_effect']['mean']==0
    with pytest.raises(ValueError):
        flip(c,a,b+.4)


def test_brier_all_negative_and_no_clamping():
    c=Cities(['a','b'])
    x=np.zeros((2,4))
    r=c.event(x,np.zeros(2),np.zeros(2))
    assert r['ap'] is None and r['brier_skill'] is None and r['recall'] is None
    assert c.residual(np.array([[1.,0.,1.,0.]]*2),np.array([.5,.5]))['expected_mse']['mean']<0


def test_stall_and_drop_are_distinct():
    low=dict(seed=3,load=125,completion=100,points=28)
    high=dict(seed=3,load=2000,completion=90,points=22,state='cleared_late')
    assert endpoint(low,high)==[28,22,6,90,1,0]
    high.update(state='standstill',completion=95)
    assert endpoint(low,high)==[28,22,6,95,0,1]
    with pytest.raises(ValueError):
        endpoint(low,dict(high,seed=4))



def test_competing_inflows_and_tied_roc():
    from atlus.simulation.phase6d_proxies import competing,auc
    assert competing(np.array([0,0,0,1]),np.array([2.,3.,4.,100.]))==26
    city=Cities(['a','b','c'])
    rate=np.array([0.,.5,1.])
    assert auc(np.ones(3),rate,city)['auc']==pytest.approx(.5)
    assert auc(rate,rate,city)['auc']==pytest.approx(1-1/18)


def test_missing_coverage_bounds():
    from atlus.simulation.phase6d_checks import sensitivity as bounds
    baseline=[[0.,0.,0.,0.,0.,1.]]*4
    changed=[[0.,0.,0.,0.,0.,0.]]*4
    b=bounds([dict(city='a',freshbaseline=baseline),dict(city='b',freshbaseline=changed,freshradius6=baseline)])
    assert b['switch_range']==[.5,1.]
    assert b['net_range']==[0.,.5]
