"""R2 tests use toy tensors for arithmetic and isolation, never for score claims."""
from copy import deepcopy
import json
import zipfile
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from torch.nn.utils import parameters_to_vector
from atlus.simulation.ann_v2_models import Predictor, prepare, statistics, tensors, objective, pool
from atlus.simulation.ann_v2_fast import combine, move
from atlus.simulation.ann_v2_compare import LIMITS, relative
from atlus.simulation.ann_v2_r2_model import RoadModel, predict_map, CELLS
from atlus.simulation.ann_v2_r2_train import RoadCache, backward, fit, jobs, key, restore
from atlus.simulation.ann_v2_r2_evaluate import factorial, road_metrics
from atlus.simulation.ann_v2_r2_colab import remaining
from atlus.simulation.ann_v2_bundle import sha


def item(seed,roads=5):
    rng = np.random.default_rng(seed)
    return prepare(dict(road=rng.random((roads,18),dtype='f'),turn=rng.random((3,14),dtype='f'),
        movement=np.array([[0,1],[1,2],[1,3]]),conflicts=np.array([[1,2,1],[2,1,0]]),
        xy=np.zeros((roads+1,2)),route=rng.random((3,9),dtype='f'),context=rng.random((1,9),dtype='f')))


def serial(m,x):
    g = tensors(x,'cpu','road')
    y,aux = [],[]
    for d in m.demand:
        scale = d[0] if m.cell[0]=='1' else 1.
        a,b = g['road'].clone(),g['turn'].clone()
        a[:,-1] *= scale
        b[:,-1] *= scale
        t = m.turn(m.norm('turn',{'turn':b}))
        h = m.propagate(g,m.road(m.norm('road',{'road':a})),t)
        s = torch.cat([m.summary(m.norm('summary',g)),pool(h,g['road'][:,0]),h.amax(0),
                       pool(h,g['road'][:,-1]),t.mean(0),d])
        y.append(m.head(s))
        if hasattr(m,'halt'):
            aux.append(m.halt(torch.cat([h,d.expand(len(a),-1)],1)).squeeze(-1))
    return torch.stack(y),torch.stack(aux) if aux else None


@pytest.mark.parametrize('cell',CELLS)
def test_factorial_equivalence(cell):
    torch.set_num_threads(1)
    torch.manual_seed(71)
    items = [item(1),item(2)]
    stats = statistics(items)
    m = RoadModel(cell,stats)
    assert not hasattr(m,'sequence')
    torch.manual_seed(71)
    original = Predictor('road',stats)
    for k,v in original.state_dict().items():
        assert torch.equal(v,m.state_dict()[k])
    graph = move(combine(items,'road'),'cpu')
    initial = graph['road'].clone()
    y = torch.rand(2,4,2)
    halt = None
    if cell[1]=='1':
        halt = torch.rand(2,4,2,2,5)
        halt[:,:3,1] = torch.nan
        halt[:,:,0,1] = torch.nan
        halt[:,:,:,:,0] = torch.nan
    actual,local = m(graph)
    for i,x in enumerate(items):
        p,a = serial(m,x)
        torch.testing.assert_close(p,actual[i],atol=LIMITS['prediction'],rtol=0)
        if a is not None:
            torch.testing.assert_close(a,local[i],atol=LIMITS['auxiliary'],rtol=0)
        baseline = original(tensors(x,'cpu','road'))[0]
        torch.testing.assert_close(baseline[3],actual[i,3])
        if cell[0]=='0':
            torch.testing.assert_close(baseline,actual[i])
        else:
            assert not torch.equal(baseline[0],actual[i,0])
    pred,aux = predict_map(m,items)
    assert aux is None
    torch.testing.assert_close(pred,actual)
    def update(step):
        net = deepcopy(m)
        opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
        before = parameters_to_vector(net.parameters()).detach()
        if step==0:
            value = sum(objective(serial(net,x),y[i],None if halt is None else halt[i])
                        for i,x in enumerate(items))/2
            value.backward()
        else:
            value = backward(net,graph,y,halt,2,step)
        grads = parameters_to_vector([p.grad for p in net.parameters()])
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return value.detach(),grads,parameters_to_vector(net.parameters()).detach()-before
    loss,grad,delta = update(0)
    for size in (1,2,4):
        v,g,u = update(size)
        assert abs(v-loss)<=LIMITS['loss']
        assert relative(grad,g)<=LIMITS['grad_rel']
        assert relative(delta,u)<=LIMITS['update_rel']
    assert torch.equal(initial,graph['road'])


def test_disconnected_and_permuted():
    torch.set_num_threads(1)
    items = [item(1),item(2,7)]
    net = RoadModel('11',statistics(items))
    together,aux = net(move(combine(items,'road'),'cpu'))
    for i,x in enumerate(items):
        alone,a = serial(net,x)
        torch.testing.assert_close(alone,together[i])
        torch.testing.assert_close(a,aux[i])
    x = items[0]
    change = np.array([3,1,2,4,0])
    alt = dict(x,road=x['road'][change],movement=np.argsort(change)[x['movement']])
    p,h = predict_map(net,[alt],auxiliary=True)
    torch.testing.assert_close(p[0],together[0])
    torch.testing.assert_close(h[0],aux[0][:,change])


class Fixture:
    def __init__(self):
        self.rows = [dict(group=str(i),fold=i+1) for i in range(5)]
        self.data = [[item(i*8+j) for j in range(8)] for i in range(5)]
        self.halts = [np.full((8,4,2,2,5),.1,'f') for _ in self.data]

    def examples(self,i,kind):
        for x in self.data[i]:
            yield x,np.full((4,2),.4,'f'),None


def test_resume_and_archive_guards(tmp_path):
    torch.set_num_threads(1)
    ds = Fixture()
    cache = RoadCache(ds,'cpu')
    spec = dict(smoke=True,epochs=1)
    args = ds,cache,tmp_path,spec,'11',1,71
    folder = fit(*args)
    with pytest.raises(ValueError):
        cache.batch(0,True)
    checkpoint = folder/'resume.pt'
    with pytest.raises(ValueError):
        restore(checkpoint,identity={})
    before = np.load(folder/'oof.npz')['pred']
    (folder/'fit.json').unlink()
    fit(*args)
    np.testing.assert_array_equal(before,np.load(folder/'oof.npz')['pred'])
    meta = json.loads((folder/'fit.json').read_bytes())
    assert meta['identity']['kind']=='r2_11'
    task = folder.name
    plan = dict(experiment=spec,jobs=[task,'r2_10-f1-s71'])
    assert remaining(tmp_path,plan)==plan['jobs']
    archive = tmp_path/(task+'.zip')
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('experiment.json',json.dumps(spec))
        for file in ('fit.json','resume.pt','oof.npz'):
            z.write(folder/file,task+'/'+file)
    archive.with_suffix('.sha256').write_text(sha(archive))
    assert remaining(tmp_path,plan)==plan['jobs'][1:]
    with pytest.raises(ValueError):
        remaining(tmp_path,dict(plan,experiment=dict(spec,epochs=2)))
    archive.with_suffix('.sha256').write_text('invalid')
    with pytest.raises(ValueError):
        remaining(tmp_path,plan)
    (folder/'oof.npz').write_bytes(b'broken')
    with pytest.raises(ValueError):
        fit(*args)
    with pytest.raises(ValueError):
        fit(ds,cache,tmp_path,dict(smoke=False,epochs=100),'10',1,71)


def test_evaluation_and_grid():
    grid = [key(*x) for x in jobs()]
    assert len(set(grid))==len(grid)==45
    assert not any('r2_00' in v for v in grid)
    d = factorial({k:np.full(10,v) for k,v in zip(CELLS,(9,7,6,3))})
    assert [s['mse_gain'] for s in d.values()]==[2.5,3.5,1.]
    y = np.ones((8,4,2,2,3))
    y[...,0] = np.nan
    y[...,1] = 0
    pred = np.nan_to_num(y[:,:,0,0])
    a = road_metrics(y,pred,np.full((8,4),.5))
    assert a['high_mse']==0 and a['high_constant']==.25 and a['average_precision']==1
    assert a['undefined_ap']==0


def test_upstream_influence_is_local():
    torch.manual_seed(41)
    x = item(12)
    model = RoadModel('11',statistics([x,item(13)]))
    graph = move(combine([x],'road'),'cpu')
    h,_ = model.encode(graph,model.demand)
    # Arc 0 feeds 1. Arc 4 has no connecting movements.
    changed = dict(graph,road=graph['road'].clone())
    changed['road'][1,15] += 1.
    after,_ = model.encode(changed,model.demand)
    assert (after[:,0]-h[:,0]).abs().max()>1e-6
    torch.testing.assert_close(after[:,4],h[:,4],atol=0,rtol=0)


def test_assess_matched_effects_and_screen():
    from atlus.simulation.ann_v2_r2_evaluate import assess
    rows = [dict(city=str(i),group=str(i),fold=i%5+1) for i in range(10)]
    y = np.zeros((10,8,4,2,2,2))
    y[...,0] = .5
    y[:,:,:3,1] = np.nan
    models = {}
    for name,error in [('trees',.2),('cnn',.2),('00',.3),('10',.2),('01',.2),('11',.1)]:
        models[name] = np.full((3,10,8,4,2),.5+error)
    result = assess(rows,y,models,np.arange(10))
    assert result['primary_pass'] and not result['models']['00']['screen']
    assert result['models']['11']['high_rmse']==pytest.approx(10)
    models['11'][:,:,:,0,0] = .99
    assert not assess(rows,y,models,np.arange(10))['primary_pass']
