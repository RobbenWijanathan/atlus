import numpy as np

from atlus.simulation.ann_v2_failures import contrasts, exposure, POLICIES
from atlus.simulation.ann_v2_failure_trips import gap, interval


def test_balanced_policy_directions():
    v = np.array([[3*(a=='S')-2*(b=='H')+5*(c=='R') for a,b,c in POLICIES]])
    z = contrasts(v)
    assert [float(z[k][0]) for k in ('signal','speed','restriction')]==[3,-2,5]


def test_gap_respects_strata_and_empty_arms():
    n,x = gap(np.array([1,0,1,1,0,0,1]),np.array([0,1,0,1,1,0,1]),
              np.array([0,0,1,1,1,1,2]))
    assert n==3
    np.testing.assert_allclose(x,1/3)
    assert gap(np.array([1,0]),np.array([1,1]),np.array([0,1]))==(0,0.)


def test_probe_counts_journeys_once_and_preserves_bank():
    x = dict(PFApaths=np.array([0,0,1,1]),PFApath_ptr=np.array([0,3,3,4]),
             PFAroad=np.array([[1.],[2.]]),PFAturn=np.zeros((1,14)),
             PFAconflicts=np.zeros((0,3),int),PFAroute=np.ones((3,9)))
    y = dict(halted=np.zeros((1,4,2,1,2)))
    y['halted'][0,3,:,0] = [[.91,np.nan],[.1,.9]]
    z = exposure(x,y,0,'PFA')
    assert z['b1_hot']==1/3 and z['b2_hot']==2/3 and z['b1_hot_repeat']==0
    assert z['b1_flow_match']==2/3


def test_interval_recomputes_tied_ranks():
    a = np.arange(10,dtype=float)
    ix = np.array([[1,1,1,0,2],[1,4,9,8,1]])
    np.testing.assert_allclose(interval(a,-a,ix),[-1,-1])
