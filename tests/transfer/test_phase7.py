"""Small analytical fixtures for demand timing, spillback direction and masks."""
import numpy as np
import pytest
import torch
from atlus.simulation.p7_features import windows
from atlus.simulation.p7_models import propagate


def sample():
    # Two probes merge into road 2. A third probe has no route.
    a=np.zeros((3,25))
    a[:,0]=[20,7.5,60]
    return dict(arc=a,src=np.array([0,1]),dst=np.array([2,2]),path=np.array([0,2,1,2]),
                dist=np.array([15.,4.,5.,20.]),offsets=np.array([0,2,4,4]),
                edge=np.ones((2,7))*2000/3,flow=np.array([1,1,2])*2000/3)


def test_merge_and_boundaries():
    a=sample()
    z=windows([1,1,2],a,np.array([599,600,0]))
    assert z['pooled'].shape==(196,)
    np.testing.assert_allclose(z['window'][:,1,:3],np.array([[1,0,1],[1,0,1],[0,2,0]])*2000/3)
    np.testing.assert_allclose(z['gate'][:,1],[ [1,2000/3,2000/3] ]*2)
    assert not z['window'][:,0,0].any()
    assert z['window'][0,1,8]>0
    assert z['ready'][0,2] and not z['ready'][2].any()
    assert z['overflow']==0


def test_no_cross_probe_turns_or_late_clamping():
    a=sample()
    z=windows([1,1,2],a,np.array([4199,4200,0]))
    assert z['overflow']==4 and not z['ready'].any()
    assert (z['gate'][:,:,0]==1).all()
    a['path'][1]=1
    with pytest.raises(ValueError):
        windows([1,1,2],a,np.zeros(3))


def test_single_road_and_no_support():
    a=sample()
    a.update(offsets=np.array([0,1,1]),path=np.array([2]),dist=np.array([10]),flow=np.array([0,0,1000]))
    z=windows([1,1,2],a,np.array([0,0]))
    assert z['gate'].shape==(0,7,3) and not z['ready'].any()
    assert z['window'][0,0,1]==1000
    a.update(offsets=np.array([0,0]),path=np.array([],dtype=int),dist=np.array([]))
    with pytest.raises(ValueError):
        windows([1,1,2],a,np.array([0]))


def test_chain_reversal_and_closed_ring():
    p=torch.tensor([[0.],[0.],[1.]],requires_grad=True)
    i,j=torch.tensor([0,1]),torch.tensor([1,2])
    w=torch.ones((2,1))
    r=propagate(p,i,j,w,'Q')
    torch.testing.assert_close(r[0].flatten(),torch.tensor([0.,.9,1.]))
    torch.testing.assert_close(r[-1].flatten(),torch.tensor([.81,.9,1.]))
    for states in (propagate(p,j,i,w,'Q'),propagate(p,i,j,w,'L'),propagate(p,i,j,w*0,'Q')):
        torch.testing.assert_close(states[-1],p)
    i,j=torch.tensor([0,1,2]),torch.tensor([1,2,0])
    q=propagate(p*.5,i,j,torch.ones_like(p),'Q')[-1]
    escape=propagate(p*.5,i,j,torch.full_like(p,.7),'Q')[-1]
    assert ((q>=escape)&(q<=1)&(q>=0)).all()
    q.sum().backward()
    assert torch.isfinite(p.grad).all()
