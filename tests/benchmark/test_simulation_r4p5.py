import json
import zipfile
import numpy as np
import pytest
import torch
from atlus.simulation.r4p5_data import encode,decode,ROOT
from atlus.simulation.r4p5_build import read_graph,f
from atlus.simulation.r4p5_features import features
from atlus.simulation.r4p5_models import Model,pack
from atlus.simulation.r4p5_train import checkpoint,restore,optimizer,decision


def test_targets():
    rng=np.random.default_rng(71)
    y=np.sort(rng.random((20,2,2)),axis=-1)
    b=rng.random((20,2))
    z=encode(y,b)
    np.testing.assert_allclose(decode(z,b,np.ones(20)),y,atol=1e-7)
    r=y-b[:,None]
    np.testing.assert_allclose((z**2).sum(1), (r**2).sum(2).mean(1)+((r[:,0]-r[:,1])**2).sum(1)/4)
    out=decode(np.array([[.9,.3,1.,1.]]),np.zeros((1,2)),np.zeros(1))
    np.testing.assert_allclose(out,.6)
    assert decision([[2,.5],[32,.5]],32)=='plateau'
    assert decision([[2,.5],[64,.4]],64)==''


@pytest.fixture(scope='module')
def examples():
    if not f.BUNDLE.exists():
        pytest.skip('requires development release')
    with zipfile.ZipFile(f.BUNDLE) as z:
        rows=f.rows(z,'inputs')
        return [read_graph(z,x) for x in rows[:3]]


def test_no_routes(examples,monkeypatch):
    def forbidden(*a,**kw):
        raise AssertionError('traffic shortcut')
    for k in ('banks','assign','snap','probes','sample','compile_inputs'):
        monkeypatch.setattr(f,k,forbidden)
    g,c=examples[0]
    a=features(g,c,g.frame.half_m/500)
    assert a['table'].shape==(144,) and a['edge'].shape[1]==6
    assert a['arc'].shape[1]==22 and a['image'].shape[1]==20
    assert abs(a['arc'][:,0].sum()-a['image'][:,8].sum())<1e-5


@pytest.mark.parametrize('kind',list('NCG'))
@pytest.mark.parametrize('tier',list('AB'))
def test_batch_and_gradients(examples,kind,tier):
    torch.manual_seed(71)
    maps=[features(g,c,g.frame.half_m/500) for g,c in examples]
    t=np.stack([m['table'] for m in maps]).astype('f')
    if tier=='B':
        t=np.pad(t,((0,0),(128,0)))
    model=Model(kind,tier,t).eval()
    pred=model(torch.tensor(t),pack(maps,kind,'cpu'))
    one=model(torch.tensor(t[:1]),pack(maps[:1],kind,'cpu'))
    torch.testing.assert_close(one,pred[:1],atol=2e-5,rtol=1e-4)
    assert pred.shape==(3,4,4)
    pred.square().mean().backward()
    if kind!='N':
        assert sum(p.grad.norm().item() for p in model.encoder.parameters() if p.grad is not None)>0
        if tier=='A':
            t[:,:-9]+=10
            torch.testing.assert_close(model(torch.tensor(t),pack(maps,kind,'cpu')),pred)
        else:
            assert not torch.allclose(model(torch.tensor(t),bypass=True),pred)


def test_resume(tmp_path):
    x=np.random.default_rng(7).normal(size=(4,144)).astype('f')
    model=Model('N','A',x)
    opt=optimizer(model)
    def step():
        opt.zero_grad()
        model(torch.tensor(x)).square().mean().backward()
        opt.step()
    step()
    checkpoint(tmp_path,model,opt,dict(step=1,signature='x'))
    (tmp_path/'99999999-corrupt.pt').write_bytes(b'bad')
    step()
    expected=[p.detach().clone() for p in model.parameters()]
    assert restore(tmp_path,model,opt,'x')['step']==1
    step()
    for p,q in zip(model.parameters(),expected):
        torch.testing.assert_close(p,q,atol=0,rtol=0)


def test_edit_reference():
    from atlus.simulation.phase5_score import resolve,graph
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
    s,t=resolve(dict(original=a,edited=b,control_reference='original'),2.5)
    u,v=resolve(dict(original=b,edited=a,control_reference='edited'),2.5)
    assert s.key==v.key and t.key==u.key
    assert graph(dict(links=a['links'][::-1]),2.5).digest==s.graph.digest
    with pytest.raises(ValueError,match='control_reference'):
        resolve(dict(original=b,edited=a),2.5)
    with pytest.raises(ValueError):
        graph(dict(links=[]),2.5)


def test_paired_resampling():
    from atlus.simulation.phase5_evaluate import contrast
    tree={str(i):dict(service=i+1) for i in range(20)}
    cnn={str(i):dict(service=i) for i in range(20)}
    assert contrast(tree,cnn,'service')['ci']==[1,1]
    with pytest.raises(ValueError):
        contrast(tree,{},'service')
