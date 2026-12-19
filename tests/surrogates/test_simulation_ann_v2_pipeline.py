"""No real labels or CUDA needed for the pipeline's contract tests."""
import json
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from atlus.simulation.ann_v2_bundle import average,expected,check_labels,LOADS,POLICIES,PROTOCOL,VERSION,open_bundle
from atlus.simulation.ann_v2_models import (NETS, Predictor, prepare, tensors, statistics,
                                            path_order, objective)
from atlus.simulation.ann_v2_train import partition, device_for, restore, checkpoint
from atlus.simulation.evaluate_v2 import metrics, bootstrap, policy_weights
from atlus.simulation.ann_v2_colab import notebook


def raw(no_paths=False):
    # One three-link path, one two-link path and one unreachable probe.
    rng = np.random.default_rng(7)
    sizes = [0,0,0] if no_paths else [3,2,0]
    ptr = np.r_[0,np.cumsum(sizes)]
    return dict(road=rng.random((4,18),dtype='f'),turn=rng.random((3,14),dtype='f'),
        movement=np.array([[0,1],[1,2],[1,3]]),conflicts=np.array([[1,2,1],[2,1,0]]),
        xy=np.zeros((5,2)),ends=np.array([[0,1],[1,2],[2,3],[2,4]]),
        paths=np.array([0,1,2,1,3])[:ptr[-1]],path_ptr=ptr,
        route=rng.random((3,9),dtype='f'),context=rng.random((1,9),dtype='f'))


def test_packed_membership_and_nested_weights():
    x = raw()
    indices,owners,sizes = path_order(x['path_ptr'])
    assert indices.tolist()==[0,3,1,4,2]
    assert owners.tolist()==[0,1,0,1,0] and sizes.tolist()==[2,2,1]
    assert path_order(np.zeros(3,int)) is None
    for panel in (0,1):
        y = np.full((8,4,2,2,2),np.nan)
        y[expected(panel)] = [.2,0]
        y[:,3,1,0] = [.8,1]
        check_labels(y,panel)
        assert np.allclose(average(y)[:,3], [.35,.25] if panel else [.5,.5])
        y[1,2,0,0] = np.nan
        with pytest.raises(ValueError):
            check_labels(y,panel)


def test_primary_engine_only_and_group_balance():
    y = np.full((3,8,4,2,2,2),np.nan)
    y[:,expected(1)] = [0.,0.]
    y[:,:,3,:,1] = [1.,1.]
    y[0,:,3,1,0,0] = .2
    p = np.zeros((3,8,4,2))
    p[2,:,:,0] = .3
    result,losses = metrics(y,p,['A','A','B'])
    np.testing.assert_allclose(losses,[50.,900.])
    assert result['high_rmse']==pytest.approx(np.sqrt(475))
    assert result['low_mae']==pytest.approx(15)
    assert result['brier']==0.
    assert result['risk_all_engines']['brier']==pytest.approx(.125)
    assert result['bins'][0]['rate']==0.
    assert result['noise_mse']==pytest.approx(25.)
    assert result['corrected_mse']==pytest.approx(450.)
    assert bootstrap(losses,losses)['mse_gain']==[0.,0.]
    assert all(np.isclose(w.sum(),1.) for w in policy_weights())
    y[0,0,3,1,0] = np.nan
    with pytest.raises(ValueError):
        metrics(y,p,['A','A','B'])


def test_split_and_gpu_guards(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='leakage'):
        partition([dict(fold=1,group='copy'),dict(fold=2,group='copy')],1)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='CUDA'):
        device_for(False)
    meta = dict(rows=[],protocol=PROTOCOL,version=VERSION,loads=LOADS,policies=POLICIES,complete=False)
    (tmp_path/'manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='Full campaign'):
        open_bundle(tmp_path)


def test_portable_fold_binding_against_independent_design():
    from atlus.simulation.plan_inbound_v2 import SPLIT, read, design
    from atlus.simulation.ann_v2_bundle import check_assignment
    rows = {c['city_id']:dict(city=c['city_id'],group=c['group'],fold=c['fold'],
            order=c['acquisition_order'],panel=c['panel']) for c in design(read(SPLIT))}
    items = list(rows.values())
    check_assignment(items[::-1])
    a,b = items[0],next(r for r in items if r['fold'] != items[0]['fold'])
    a['city'],b['city'] = b['city'],a['city']
    with pytest.raises(ValueError,match='assignment'):
        check_assignment(items)


def test_invalid_auxiliary_or_unexpected_input_columns():
    from atlus.simulation.ann_v2_bundle import check_auxiliary, check_fields, FIELDS, SHARED
    fields = list(SHARED)+[p+k for p in POLICIES for k in FIELDS]
    check_fields(fields)
    for extra in ('city_id','elapsed','backlog','PFApoints'):
        with pytest.raises(ValueError):
            check_fields(fields+[extra])
    aux = np.full((8,4,2,2,5),np.nan)
    aux[expected(0)] = [0,1,.5,np.nan,.8]
    check_auxiliary(aux,0,5)
    for value in (np.inf,-.1,1.1):
        corrupt = aux.copy()
        corrupt[0,0,0,0,0] = value
        with pytest.raises(ValueError):
            check_auxiliary(corrupt,0,5)
    aux[0,0,0,1,1] = .2
    with pytest.raises(ValueError):
        check_auxiliary(aux,0,5)


def test_notebook_and_source_are_in_sync():
    data = notebook()
    assert json.loads(Path('notebook/05_road_network_v2.ipynb').read_bytes())==data
    for cell in data['cells']:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),'<notebook>','exec')


@pytest.mark.parametrize('kind',NETS)
def test_all_models_backpropagate_and_reload(tmp_path,kind):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    x = prepare(raw(),kind.endswith('_geometry'))
    model = Predictor(kind,statistics([x]))
    batch = tensors(x,'cpu',kind)
    pred,aux = model(batch)
    assert pred.shape==(4,2) and ((pred>0)&(pred<1)).all()
    missing = torch.full((4,2,2,4),float('nan'))
    loss = objective((pred,aux),torch.ones_like(pred),missing)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    checkpoint(tmp_path/'model.pt',dict(identity=dict(kind=kind),model=model.state_dict()))
    restored = restore(tmp_path/'model.pt','cpu')
    torch.testing.assert_close(restored(batch)[0],pred,atol=0,rtol=0)
    zero = tensors(prepare(raw(True),kind.endswith('_geometry')),'cpu',kind)
    assert torch.isfinite(restored(zero)[0]).all()


def test_road_permutation_connectivity_and_path_order():
    torch.manual_seed(23)
    x = prepare(raw())
    model = Predictor('route',statistics([x])).eval()
    batch = tensors(x,'cpu','route')
    old = model(batch)[0]
    idx = torch.tensor([3,2,1,0])
    relabeled = dict(batch,road=batch['road'][idx],movement=idx[batch['movement']],
                     visits=idx[batch['visits']])
    torch.testing.assert_close(old,model(relabeled)[0],rtol=1e-5,atol=1e-6)
    h = model.road(model.norm('road',batch))
    context = model.encode_routes(batch,h)
    reverse = dict(batch,visits=batch['visits'][[4,1,2,3,0]])
    assert not torch.allclose(context,model.encode_routes(reverse,h))
    changed = dict(batch,movement=torch.tensor([[0,2],[2,1],[2,3]]))
    assert not torch.equal(old,model(changed)[0])
    clean = prepare(raw(),True)
    dirty = raw()
    dirty['road'][:,-1] += 1e4
    dirty['turn'][:,-1] += 1e4
    dirty['route'] += 1e4
    dirty['context'][:,6:] += 1e4
    for key in ('summary','road','turn'):
        np.testing.assert_array_equal(clean[key],prepare(dirty,True)[key])


def test_resuming_optimizer_reproduces_uninterrupted_cpu_fit(tmp_path):
    from atlus.simulation.ann_v2_train import train
    class Mini:
        def __init__(self):
            self.data = [[prepare(raw()) for _ in range(8)] for _ in range(3)]
        def examples(self,i,kind):
            for x in self.data[i]:
                yield x,np.ones((4,2),dtype='f')*i/2,None
    ds = Mini()
    # A held-out outlier must never enter the fitted normalization.
    ds.data[2][0]['road'][0,0] = 1.e6
    job = dict(kind='dense',seed=71,fold=1,lr=.001)
    first,second = tmp_path/'a',tmp_path/'b'
    first.mkdir()
    second.mkdir()
    args = ds,{'a':[0],'b':[1]},[2],job
    train(*args,first,'cpu',1)
    a,_ = train(*args,first,'cpu',2)
    b,_ = train(*args,second,'cpu',2)
    np.testing.assert_array_equal(a,b)
    loaded = restore(first/'resume.pt','cpu')
    assert loaded.scale_road[0,0]<1
    with pytest.raises(ValueError,match='different fit'):
        train(*args[:-1],dict(job,seed=72),first,'cpu',2)


def test_auxiliary_unobserved_roads_and_fraction_weighting():
    est = torch.zeros(4,2)
    aux = torch.ones(4,3)
    halted = torch.full((4,2,2,3),float('nan'))
    assert objective((est,aux),est,halted)==0
    halted[3,0,0,1] = 0
    halted[3,1,:,0] = 1
    # Last load has one completely wrong bank and one perfect bank.
    assert float(objective((est,aux),est,halted))==pytest.approx(.1/4/2)
