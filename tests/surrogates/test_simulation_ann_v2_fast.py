"""Serial vs cached, disconnected policy batches. No SUMO or Colab required."""
from copy import deepcopy
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from atlus.simulation.ann_v2_models import NETS, Predictor, prepare, tensors, statistics, objective
from atlus.simulation.ann_v2_compare import check, LIMITS
from atlus.simulation.ann_v2_fast import (BatchCache, combine, forward, move, epoch,
                                         share_inputs, loss_sum)


def draw(seed,paths=(2,3,0),roads=5):
    rng = np.random.default_rng(seed)
    turns = np.array([[0,1],[1,2],[1,3]])
    ptr = np.cumsum([0,*paths])
    return dict(road=rng.random((roads,18),dtype='f'),turn=rng.random((3,14),dtype='f'),
           movement=turns,conflicts=np.array([[1,2,1],[2,1,0]]),
           xy=np.zeros((roads+1,2)),ends=np.array([[i,i+1] for i in range(roads)]),
           paths=np.arange(ptr[-1])%roads,path_ptr=ptr,
           route=rng.random((len(paths),9),dtype='f'),context=rng.random((1,9),dtype='f'))


class Cohort:
    def __init__(self,kind):
        self.data = [[prepare(draw(i*10+j),kind.endswith('geometry')) for j in range(8)]
                     for i in range(3)]
        for rows in self.data:
            share_inputs(rows)

    def examples(self,i,kind):
        label = np.full((4,2),.1*(i+1),dtype='f')
        if kind=='aggregate':
            yield dict(summary=np.mean([x['summary'] for x in self.data[i]],axis=0)),label,None
            return
        for j,x in enumerate(self.data[i]):
            h = np.full((4,2,2,len(x['road'])),.01*j,dtype='f')
            h[:3,1] = np.nan
            h[:,:,:,0] = np.nan
            yield x,label+j*.03,h if kind=='aux' else None


@pytest.mark.parametrize('kind',NETS)
def test_training_equivalence(kind):
    torch.set_num_threads(1)
    torch.manual_seed(71)
    ds = Cohort(kind)
    model = Predictor(kind,statistics(ds.data[0]))
    cache = BatchCache(ds,kind,'cpu',max_visits=15)
    diff = check(ds,0,model,cache,'cpu')
    for key,value in diff.items():
        assert value<=LIMITS[key],(kind,key,value)
    first = cache.get(0)
    assert first is cache.get(0) and cache.builds==1
    assert sorted(idx for block in first for idx in block[0])==list(range(1 if kind=='aggregate' else 8))


@pytest.mark.parametrize('kind',['route','aux','shuffled','junction'])
def test_no_messages_across_unrelated_maps(kind):
    torch.manual_seed(3)
    items = [prepare(draw(3)),prepare(draw(4,(0,4,2),6)),prepare(draw(5,(0,0,0),4))]
    net = Predictor(kind,statistics(items))
    together,aux = forward(net,move(combine(items,kind),'cpu'))
    for i,x in enumerate(items):
        alone,a = net(tensors(x,'cpu',kind))
        torch.testing.assert_close(alone,together[i],rtol=1e-5,atol=1e-6)
        if a is not None:
            torch.testing.assert_close(a,aux[i],rtol=1e-5,atol=1e-6)


def test_epoch_equal_parent_weights_and_evicted_reuse():
    torch.manual_seed(7)
    ds = Cohort('aux')
    cache = BatchCache(ds,'aux','cpu',limit_mib=0,max_visits=15)
    ref = Predictor('aux',statistics(ds.data[0]))
    trial = deepcopy(ref)
    groups = {'x':[0,1],'y':[2]}
    for net,c in [(ref,None),(trial,cache)]:
        opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
        epoch(net,opt,ds,groups,'cpu','aux',[1,0],c)
    for a,b in zip(ref.parameters(),trial.parameters()):
        torch.testing.assert_close(a.grad,b.grad,atol=1e-7,rtol=2e-4)
    assert len(cache.packing)==9 and not cache.cached
    snapshot = cache.packing[0,(0,1,2)]
    cache.get(0)
    assert snapshot is cache.packing[0,(0,1,2)]
    assert ds.data[0][0]['paths'] is ds.data[0][1]['paths']
    assert ds.data[0][0]['road'] is not ds.data[0][1]['road']
