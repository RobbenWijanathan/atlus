import numpy as np
import pytest
from atlus.simulation.ann_v2_r3_audit import compare_way


def test_way_directions_and_unmatched():
    ways = {'1': (('a','m','b'), 'yes'), '2': (('a','b'), '-1')}
    assert compare_way(ways,'1','a','b',True) == 'agree'
    assert compare_way(ways,'1','a','b',False) == 'conflict'
    assert compare_way(ways,'2','a','b',True) == 'conflict'
    assert compare_way(ways,'2','b','a',True) == 'agree'
    assert compare_way(ways,'1','a','x',True) == 'unresolved'
    assert compare_way(ways,'[1,2]','a','b',True) == 'unresolved'


torch = pytest.importorskip('torch')
from atlus.simulation.ann_v2_r3_inputs import prepare_policy, batch
from atlus.simulation.ann_v2_r3_models import Vision, Graph, RegionContext, demand_messages
from atlus.simulation.ann_v2_models import Predictor, statistics
from atlus.simulation.ann_v2_fast import combine, move, forward


def sample(n=5, seed=1):
    rng = np.random.default_rng(seed)
    xy = np.stack([np.linspace(-7100,7200,n+1),rng.uniform(-500,500,n+1)],axis=1)
    ends = np.array([[i,i+1] for i in range(n)])
    route = np.zeros((4096,9),dtype='f')
    route[3:,2] = 1
    return dict(xy=xy, ends=ends, centerline=xy[ends].reshape(-1,2),
                shape_ptr=np.arange(n+1)*2, road=rng.random((n,18),dtype='f'),
                turn=rng.random((3,14),dtype='f'),movement=np.array([[0,1],[1,2],[2,3]]),
                conflicts=np.array([[0,1,1],[1,0,0]]), paths=np.array([0,1,0,1,2]),
                path_ptr=np.array([0,2,4]+[5]*4094),route=route,context=np.zeros((1,9)))


def test_demand_and_overflow():
    x = sample()
    a = prepare_policy(x,'graph')
    assert 'paths' not in a
    assert list(a['region']%10)[::4] == [0,9]
    z = batch([a],'graph')
    assert z['od'].tolist()==[[0,1],[0,1],[2,2]]
    h = torch.arange(5.).reshape(5,1)
    out = demand_messages(h,z['od'])
    assert out[:,:2].tolist()==[[1,0],[0,0],[2,2],[0,0],[0,0]]
    assert out[0,2].item()==pytest.approx(np.log(3))
    assert demand_messages(h,z['od'][:0]).count_nonzero()==0
    x['route'][0,2]=1
    with pytest.raises(ValueError):
        prepare_policy(x,'graph')


@pytest.mark.parametrize('kind,cls,total',[('vision',Vision,262594),('graph',Graph,207714)])
def test_batch_gradients_and_baseline(kind,cls,total):
    torch.manual_seed(71)
    items = [prepare_policy(sample(n,n),kind) for n in (5,8)]
    stats = statistics(items)
    model = cls(stats)
    assert sum(p.numel() for p in model.parameters())==total
    data = batch(items,kind)
    y = model(data)
    assert y.shape==(2,4,2) and torch.isfinite(y).all()
    serial = torch.cat([model(batch([a],kind)) for a in items])
    torch.testing.assert_close(y,serial,atol=2e-5,rtol=0)
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.context.attention.in_proj_weight.grad.abs().sum()>0
    if kind=='graph':
        assert model.od.weight.grad.abs().sum()>0
    old = Predictor(model.kind,stats)
    old.load_state_dict({k:model.state_dict()[k] for k in old.state_dict()})
    model.context.enabled=False
    if kind=='graph':
        model.use_od=False
    ref=forward(old,move(combine(items,old.kind),'cpu'))[0]
    torch.testing.assert_close(model(data),ref,atol=2e-6,rtol=0)


from atlus.simulation.graph_v2 import Drawing, Link, compile_graph
from atlus.simulation.ann_v2_r3_edits import choose, inherited, city_selection, signatures
from atlus.simulation.policy_v2 import realize


def test_edit_selection_and_controls():
    xy = ((0,0),(50,0),(50,50),(0,50),(120,60))
    links = [Link(str(i),str(j),(xy[i],xy[j])) for i,j in
             [(0,1),(1,0),(1,2),(2,1),(2,3),(3,2),(3,0),(0,3),(0,2),(2,4),(4,2)]]
    g = compile_graph(Drawing(tuple(links),protected=tuple(map(str,range(5)))))
    for edit,delta in [('removal',2),('reversal',0)]:
        child,i = choose(g,'fixture',edit)
        assert child.nodes == g.nodes and len(child.arcs)==len(g.arcs)-delta
        assert (120.,60.) not in g.roads[i].points
        assert choose(g,'fixture',edit)[0].digest == child.digest
        control,changed = inherited(g,child,'SHR')
        assert len(changed)==2 and control.graph_hash==child.digest
        old = dict(zip(signatures(g),realize(g,'SHR').speeds_kmh))
        for key,speed in zip(signatures(child),control.speeds_kmh):
            assert old.get(key,speed)==speed


def test_assignment():
    rows = [dict(fold=f,group=str(10*f+i),city=str(10*f+i)) for f in range(1,6) for i in range(6)]
    assert city_selection(rows)==city_selection(rows[::-1])
    assert len(city_selection(rows))==20


def test_graph_relabeling_and_empty_demand():
    x = sample()
    x['paths'] = np.empty(0,dtype=int)
    x['path_ptr'][:] = 0
    x['route'][:,2]=1
    a = prepare_policy(x,'graph')
    order = np.array([3,4,1,0,2])
    y = dict(x,road=x['road'][order],ends=x['ends'][order],
             movement=np.argsort(order)[x['movement']])
    b = prepare_policy(y,'graph')
    model = Graph(statistics([a]))
    result = model(batch([a,b],'graph'))
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result[0],result[1])


def test_regional_mask_and_orientation():
    from atlus.simulation.ann_v2_r3_models import ImageContext
    assert ImageContext().regions[[0,31,992,1023]].tolist()==[56,63,0,7]
    layer = RegionContext(10)
    h = torch.randn(5,64,requires_grad=True)
    idx = torch.tensor([0,1,0,1,99])
    rows = layer(h,idx,torch.tensor([0,0,1,1,1]),2)
    rows[0].sum().backward()
    assert h.grad[1].abs().sum()>0
    assert not h.grad[2:].count_nonzero()


def test_unreachable_and_bad_pointers():
    for k in (-1, 100):
        x = sample()
        x['paths'][0]=k
        with pytest.raises(ValueError):
            prepare_policy(x,'graph')
    x = sample()
    x['path_ptr'][1:3] = [4,2]
    with pytest.raises(ValueError):
        prepare_policy(x,'graph')


def test_fixed_area_ids_and_access(tmp_path):
    from atlus.simulation.ann_v2_r3_stage import area_ledger,read
    (tmp_path/'routes.xml').write_text('<routes><vehicle id="0"/></routes>')
    (tmp_path/'requests.csv').write_text(
        'id,scheduled,distance,edge_from,from_m,edge_to,to_m,status,route_m\n'
        '0,3,3000,2,2,5,3,pending,3500\n')
    area_ledger(tmp_path, (np.array([1]),[4000,3000],[0,50],[7,3]))
    rows = read(tmp_path/'area_requests.csv')
    assert rows[0]['status']=='unsnappable'
    assert rows[1]['id']=='1' and float(rows[1]['walk_seconds'])==36.
    assert 'id="1"' in (tmp_path/'routes.xml').read_text()
    assert not (tmp_path/'requests.csv').exists()


def test_restore_training_step_and_futility(tmp_path):
    from atlus.simulation.ann_v2_r3_train import epoch, save_state, resume, lower_bound
    row = prepare_policy(sample(),'graph')
    data = {2:([row]*8,np.ones((8,4,2),dtype='f'))}
    stats = statistics([row])
    model = Graph(stats)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    rng = np.random.default_rng(74)
    def step(m,o,r):
        epoch(m,o,data,{'fixture':[2]},r,2)
    step(model,opt,rng)
    identity={'encoder':'graph','fold':1}
    save_state(tmp_path/'resume.pt',identity,1,model,opt,rng,2.)
    with pytest.raises(ValueError):
        resume(tmp_path/'resume.pt',dict(identity,fold=4),'cpu')
    other,o,r,ep,elapsed = resume(tmp_path/'resume.pt',identity,'cpu')
    assert (ep,elapsed)==(1,2.)
    step(model,opt,rng)
    step(other,o,r)
    for a,b in zip(model.parameters(),other.parameters()):
        assert torch.equal(a,b)
    assert lower_bound([100]*24)==5
    with pytest.raises(ValueError):
        lower_bound([1,np.nan])
