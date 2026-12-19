"""Checks of sampled persistence, episode eligibility and traffic-weighted overlap."""
import numpy as np
from atlus.simulation.p7_traces import loops,persistent
from atlus.simulation.p7_trace_stats import null,overlap,ranking
from atlus.simulation.phase6d_stats import Cities


def test_feeders_are_not_loops():
    assert loops({'a':'b','b':'c','c':'b','d':'e'})=={'b','c'}
    assert not loops({'a':'b','b':'c'})


def test_stable_membership_and_gap():
    frame={'a':('e0_0',2.,'b',2.),'b':(':1',4.,'a',3.)}
    mid=dict(frame,b=(':1',4.5,'a',3.5))
    still,cycles=persistent([frame,mid,frame])
    assert len(still)==2 and cycles==[{'a','b'},set()]
    still,cycles=persistent([frame,dict(frame,b=(':1',4.6,'a',2.)),frame])
    assert set(still)=={'a'} and not any(cycles)
    still,cycles=persistent([frame,dict(frame,a=('e0_0',2.,'x',2.)),frame])
    assert len(still)==2 and not any(cycles)
    assert persistent([{},frame,frame])[0]=={}


def test_jaccard_and_weighted_null():
    w=np.array([.1,.9,0.])
    rng=np.random.default_rng(10)
    assert overlap(set(),set()) is None
    assert overlap({1,2},{2,3})==1/3
    assert null({0,1},{1,2},w,rng)==1.
    assert null({0},{0,1,2},w,rng) is None
    assert abs(null({1},{0},w,rng,10000)-.9)<.02


def test_city_ranking():
    w=Cities(['a','a','b','b'])
    y=np.array([0,1,1,0])
    np.testing.assert_allclose(ranking(y,y,w),1)
    np.testing.assert_allclose(ranking(y*0,y,w),.5)
    np.testing.assert_allclose(ranking(1-y,y,w),0)
