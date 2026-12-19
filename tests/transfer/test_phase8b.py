import numpy as np
import torch
from atlus.simulation.p7_road import counts,Network,features


def test_count_partition():
    x=torch.tensor([.1,1.,0.,.5],dtype=torch.float64)
    v=torch.tensor([.2,.9,.3,.1],requires_grad=True,dtype=torch.float64)
    p=x/x.sum()
    q=v/v.sum()
    d=(x*(p.clamp_min(1e-12).log()-q.log())).sum()
    torch.testing.assert_close(counts(v,x).sum(),counts(v.sum(),x.sum())+d)
    assert d>0
    counts(v,x).sum().backward()
    torch.testing.assert_close(v.grad,1-x/v)
    torch.testing.assert_close(counts(v,0*x).sum(),v.sum())


def test_road_order_and_unvisited():
    m=dict(arc=np.ones((3,24)),edge=np.ones((2,8)),window=np.ones((2,7,13)),
           live=np.array([0,1]),src=np.array([0,1]),dst=np.array([1,2]))
    x=features(m)
    assert x.shape==(3,167) and np.isfinite(x).all()
    assert not x[2,24:115].any()
    b=dict(x=torch.tensor(x),context=torch.ones(1,4),flow=torch.tensor([1.,1.,0.]),
           owner=torch.zeros(3,dtype=torch.long))
    model=Network(167)
    out=model(b)
    torch.testing.assert_close(out[1][0],out[0].sum(0))
    assert (out[0]>0).all()
    for k in ('x','flow','owner'):
        b[k]=b[k].flip(0)
    torch.testing.assert_close(out[2],model(b)[2])
