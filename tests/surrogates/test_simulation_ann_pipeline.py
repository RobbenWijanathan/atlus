import numpy as np
import pytest

from atlus.simulation.ann_export import targets
from atlus.simulation.ann_inputs import encode, members
from atlus.simulation.ann_notebook import notebook
from atlus.simulation.geometry import Network
from atlus.simulation.repeat_inbound import BANKS, LOADS, engines


def test_manifest_contains_only_the_planned_groups():
    rows = members()
    assert len(rows)==len({r['city_id'] for r in rows})==75
    assert len({r['group'] for r in rows})==72
    assert sum(r['role']=='pilot_train' for r in rows)==24
    assert sum(r['role']=='development' for r in rows)==51
    assert all(r['original_split']=='development' for r in rows)


def test_reversals_and_input_order():
    links = [('a','b',[[0,0],[10,0]],True), ('b','a',[[10,0],[0,0]],True),
             ('b','c',[[10,0],[10,25]],False)]
    roads,moves = encode(Network(links))
    assert len(roads)==3 and len(moves)==3
    assert moves[:,2].sum()==2
    assert np.allclose(moves[moves[:,2]==0,:2],[[0,1]])
    renamed = [(b+'1',c+'1',np.asarray(p)@np.array([[0,1],[-1,0]]),a)
               for b,c,p,a in reversed(links)]
    for original,new in zip((roads,moves),encode(Network(renamed))):
        np.testing.assert_allclose(sorted(original.tolist()),sorted(new.tolist()))


def test_balanced_targets_reject_duplicates_and_bad_queues():
    rows = [dict(city_id='a',load=n,bank=b,engine=d,points=50,running=n//10,
                 waiting=0,backlog=.1) for b in BANKS for d in engines(b) for n in LOADS]
    y = targets(['a'],rows[::-1])
    assert y.shape==(1,2,5,2,2) and (y[...,1]>=.1).all()
    for invalid in (rows[:-1],rows+[rows[0]],rows[:-1]+[rows[0]],rows[:-1]+[dict(rows[-1],backlog=0)]):
        with pytest.raises(ValueError):
            targets(['a'],invalid)


def test_notebook_compiles():
    nb = notebook('0'*64)
    assert nb['metadata']['accelerator']=='GPU'
    for cell in nb['cells']:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),'cell','exec')


def test_trainer_group_safety_and_normalization():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from atlus.simulation.ann_train import partitions,normalize,weights,design_matrix
    rows = members()
    d = {k:np.array([r[k] for r in rows]) for k in ('role','group')}
    d['fold'] = np.array([int(r['outer_fold'] or 0) for r in rows])
    seen = []
    for _,train,test in partitions(d):
        assert all(i in train for i in np.flatnonzero(d['fold']==0))
        seen.extend(test)
        g = d['group'][train]
        w = weights(g)
        for name in set(g):
            assert w[g==name].sum()==pytest.approx(1.)
    assert sorted(seen)==list(np.flatnonzero(d['fold']))
    d['summary'] = np.array([[1.],[3.],[9999.]])
    z,stats = normalize(design_matrix(d,'I0'),[0,1])
    assert stats['mean']==[2.] and z[-1,0]==9997
    d['group'][d['fold']==1] = d['group'][d['fold']==2][0]
    with pytest.raises(ValueError):
        list(partitions(d))


def test_deepsets_respects_graph_boundaries_and_order():
    torch = pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from atlus.simulation.ann_train import InboundNet
    torch.manual_seed(1)
    model = InboundNet(40,True)
    x = torch.randn(2,40)
    bags = {k:(torch.randn(5,n),torch.tensor([2,3])) for k,n in [('road',11),('turn',7)]}
    original = model(x,bags)
    shuffled = {k:(q[[1,0,4,2,3]],s) for k,(q,s) in bags.items()}
    torch.testing.assert_close(original,model(x,shuffled))
    shuffled['road'][0][2:] += 1000
    torch.testing.assert_close(original[0],model(x,shuffled)[0])
