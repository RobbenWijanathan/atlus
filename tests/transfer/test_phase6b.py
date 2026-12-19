import numpy as np
import pytest
from atlus.simulation.r4p6_data import schedule,decode
from atlus.simulation.phase6_score import resolve,inputs


def test_jobs():
    jobs=schedule('NCG')+schedule('T')
    assert len(jobs)==len(set(jobs))==23
    assert [k for _,k,_,_ in jobs[:9]]==list('NCG'*3)
    assert [f for _,k,f,_ in jobs if k=='D']==[1,2,3]


def test_compiler():
    def grid(extra):
        links=[]
        for x in range(-1000,1001,250):
            for y in range(-1000,1001,250):
                for u,v in ((x+250,y),(x,y+250)):
                    if max(u,v)>1000 or (x==0 and u==250 and y!=0 and not (extra and y==500)):
                        continue
                    for a,b in [((x,y),(u,v)),((u,v),(x,y))]:
                        links.append(dict(u=str(a),v=str(b),points=[a,b]))
        return dict(links=links)
    a,b=grid(False),grid(True)
    first,edited=resolve(dict(original=a,edited=b,control_reference='original'),2.5)
    reverse,base=resolve(dict(original=b,edited=a,control_reference='edited'),2.5)
    assert first.key==base.key and edited.key==reverse.key
    x,offset,m=inputs(first,2.5,'B')
    assert x.shape==(1,280) and m['arc'].shape[1]==24 and m['edge'].shape[1]==8
    np.testing.assert_array_equal(offset,x[:,[0,2]])
    assert m['image'].shape[1]==32
    assert not (m['edge'][:,2:4].sum(1)>1).any()
    with pytest.raises(ValueError):
        resolve(dict(original=dict(links=[])),2.5)
    with pytest.raises(ValueError):
        decode(np.full((1,4),np.nan),offset,np.ones(1))


def test_loss():
    torch=pytest.importorskip('torch')
    from atlus.simulation.r4p6_train import components
    pred=torch.ones(2,4,6,requires_grad=True)
    score,risk=components(pred,torch.zeros(2,4),torch.zeros(2,2),
                          torch.tensor([.25,.75]),torch.tensor([1.,0.]))
    assert score.item()==4 and risk.item()==1
    (score+.04*risk).backward()
    assert pred.grad[1,:,4:].abs().sum()==0
    assert pred.grad[0,:,4:].sum().item()==pytest.approx(.08)
