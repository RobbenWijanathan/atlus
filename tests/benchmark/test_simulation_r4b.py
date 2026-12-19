import copy
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from atlus.simulation.r4b_data import Panel, ROOT
from atlus.simulation.r4b_models import Model, anchor, prefix
from atlus.simulation.r4b_train import Batch, step, optimizer, save, restore, schedule, rate, decision


@pytest.fixture(scope='module')
def panel():
    if not (ROOT/'manifest.json').exists():
        pytest.skip('Build local training cache first')
    return Panel()


def test_projection():
    torch.manual_seed(17)
    x = torch.randn(3,16,dtype=torch.double,requires_grad=True)
    s = torch.tensor([.001,.46,.999],dtype=torch.double,requires_grad=True)
    w = torch.rand_like(x).softmax(1)
    assert torch.autograd.gradcheck(lambda a,b:anchor(a,w,b),(x,s))
    torch.testing.assert_close((w*anchor(x,w,s)).sum(1),s,rtol=0,atol=1e-12)


def test_order():
    f,b = prefix(torch.tensor([[2.],[6.],[100.]]),torch.tensor([0,0,2]),
                 torch.tensor([2,2,3]),torch.arange(3))
    assert f.tolist()==[[2.],[4.],[100.]]
    assert b.tolist()==[[4.],[6.],[100.]]


def test_schedule(panel):
    assert rate(5)==.0006 and rate(120)==rate(160)==.00003
    seen = []
    for fold in range(1,4):
        fit,stop,assess = panel.split(fold)
        seen.extend(assess)
        for epoch in range(1,9):
            order = schedule(panel,fit,71,epoch)
            assert set(order)<=set(fit)
            assert len(order)==len(set(panel.base[order]))==len(set(panel.base[fit]))
    assert sorted(seen)==list(range(757))
    history = dict.fromkeys(range(5,61,5),1.)
    assert decision(history,[1.]*60)=='plateau'
    assert decision(history,list(range(100,40,-1))) is None
    assert decision({k:1/k for k in range(5,121,5)},[1.]*120) is None


def test_reject(tmp_path):
    from atlus.simulation.r4b_features import verify, validate_input
    row = dict.fromkeys(('key','graph','controls','km','workload','offered','radius'))
    validate_input(row)
    for field in ('base','rule','family','points','gain','se','finish_given_route'):
        with pytest.raises(ValueError):
            validate_input(dict(row,**{field:1}))
    invalid = tmp_path/'bad.zip'
    invalid.write_bytes(b'bad')
    with pytest.raises(ValueError,match='Release'):
        verify(invalid)


@pytest.mark.parametrize('kind',['V','G'])
def test_neural(panel,kind,tmp_path):
    torch.manual_seed(71)
    torch.set_num_threads(1)
    fit = panel.split(1)[0]
    ids = fit[[0,4]]
    batch = Batch(panel,fit,kind)
    model = Model(kind,panel.common.shape[-1],panel.change.shape[-1]).eval()
    args = batch.inputs(ids[:1])
    maps,x,loc,c,s,t,same = args
    pi = torch.stack([m['pi'] for m in maps])
    with torch.no_grad():
        y,cell,gross = model(*args)
        torch.testing.assert_close((cell[0]*pi).sum(1),y[0,:,0],atol=1e-6,rtol=0)
        assert (y[:,:,:3].diff()>=0).all()
        a,b = y[0,:,0]
        assert abs(a-b)-1e-6<=gross<=min(a+b,2-a-b)+1e-6
        rev = model(maps[::-1],x.flip(0),loc.flip(0),c,s.flip(0),t.flip(0),same)
        for result,ref in zip(rev,(y.flip(1),cell.flip(1),gross)):
            torch.testing.assert_close(result,ref,rtol=1e-4,atol=2e-5)
        ident = model([maps[0]]*2,x[[0,0]],loc[[0,0]],c*0,s[[0,0]],t[[0,0]],~same)
        assert ident[2].item()==0
        torch.testing.assert_close(ident[0][:,0],ident[0][:,1])
        other = model(*batch.inputs(ids[::-1].copy()))
        double = Batch(panel,fit,kind,dtype=torch.double)
        reference = copy.deepcopy(model).double()(*double.inputs(ids[:1]))
        for fp32,fp64,joined in zip((y,cell,gross),reference,other):
            torch.testing.assert_close(fp32,fp64.float(),atol=3e-5,rtol=1e-4)
            torch.testing.assert_close(fp32,joined[1:],atol=3e-5,rtol=1e-4)
    opt = optimizer(model)
    loss,norms = step(model,opt,batch,ids[:1],True)
    assert len(norms)==8 and np.isfinite(norms).all()
    save(tmp_path,model,opt,dict(signature=['test'],train=[loss]))
    step(model,opt,batch,ids[1:])
    (tmp_path/'005-bad.pt').write_bytes(b'interrupted')
    resumed = copy.deepcopy(model)
    new_opt = optimizer(resumed)
    with pytest.raises(ValueError):
        restore(tmp_path,resumed,new_opt,['modified'])
    restore(tmp_path,resumed,new_opt,['test'])
    step(resumed,new_opt,batch,ids[1:])
    for a,b in zip(model.parameters(),resumed.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_tree_projection():
    pytest.importorskip('catboost')
    from atlus.simulation.r4b_trees import project
    from scipy.optimize import isotonic_regression
    x = np.random.default_rng(23).normal(size=(100,4))
    ref = np.array([isotonic_regression(row[:3]).x for row in x]).clip(0,1)
    np.testing.assert_allclose(project(x)[:,:3],ref,atol=1e-14)


def test_reference(panel):
    from atlus.simulation.r4b_evaluate import references, report, compare
    ref = references(panel)['primary']
    assert abs(ref['static']-9.495946893)<1e-6
    assert abs(ref['static_edit']-.7024335117)<1e-6
    ideal = dict(y=panel.y,delta=panel.delta,gross=panel.gross,cell=panel.cell)
    r = report(panel,ideal)
    assert r['index_mae']==0 and r['violations']==0
    assert r['severe']==dict(n=5,missed_completion_warning=0,missed_joint=0)
    assert compare(panel,ideal,ideal)['edit']['interval']==[0.,0.]


def test_shuffle(panel):
    import zipfile
    from atlus.simulation import r4b_features as f
    import json
    with zipfile.ZipFile(f.BUNDLE) as z:
        first = f.rows(z,'inputs')[0]
        raw = json.loads(z.read('train/graphs/'+first['graph']+'.json'))
        control = json.loads(z.read('train/controls/'+first['controls']+'.json'))
    raw.update(frame=f.Frame(**raw['frame']),roads=tuple(f.Road(**x) for x in raw['roads']),
               arcs=tuple(f.Arc(**x) for x in raw['arcs']))
    inputs = [first,dict(first,key='other',offered='2000')]
    def compute(order):
        return dict(f.compile_inputs(f.Graph(**raw),control,float(first['km']),first['workload'],500,order))
    a,b = compute(inputs),compute(inputs[::-1])
    for k in a:
        for field in a[k]:
            np.testing.assert_array_equal(a[k][field],b[k][field])
    assert np.array_equal(a[first['key']]['path'],a['other']['path'])


def test_rotated_splat():
    from atlus.simulation.r4b_features import render
    xy = np.array([[-.421,-.151],[.231,.312]])
    od = xy[None]
    arc = np.ones((1,25))
    arc[0,0] = np.linalg.norm(xy[1]-xy[0])*1000
    def dense(x):
        data = render([x*1000],arc,np.ones((2,9)),x,x[None],1000)
        a = np.zeros((65536,32))
        a[data['pixel']] = data['image']
        return a.reshape(256,256,32)
    a = np.rot90(dense(xy),-1)
    b = dense(xy[:,::-1]*[-1,1])
    np.testing.assert_allclose(np.roll(a[:,:,:8],2,axis=2),b[:,:,:8],atol=1e-9)
    np.testing.assert_allclose(a[:,:,16:],b[:,:,16:],atol=1e-9)


def test_checkpoint_queue(panel,tmp_path,monkeypatch):
    """Exercise real stop, save, reload and assess paths on fit examples only."""
    from atlus.simulation import r4b_train as queue
    p = copy.copy(panel)
    fit = p.split(1)[0]
    ids = fit[p.primary[fit]]
    monkeypatch.setattr(p,'split',lambda _: (ids[:1],ids[1:2],ids[2:3]))
    monkeypatch.setattr(queue,'decision',lambda *_:'smoke')
    torch.set_num_threads(1)
    queue.train(p,tmp_path,'V',1,71,'cpu')
    with np.load(tmp_path/'predictions.npz') as z:
        old = z['y']
    queue.train(p,tmp_path,'V',1,71,'cpu')
    with np.load(tmp_path/'predictions.npz') as z:
        np.testing.assert_array_equal(z['y'],old)
    assert len(list(tmp_path.glob('*.pt')))==1
