"""R1. Static, label-independent inputs and a matched visit test."""
import json
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from atlus.simulation.ann_v2_raster import rasterize, sparse
from atlus.simulation.ann_v2_models import Predictor, prepare, tensors, statistics, DIMS, PRIMARY
from atlus.simulation.ann_v2_train import restore, checkpoint, experiment
from atlus.simulation.ann_v2_fast import BatchCache, forward
from atlus.simulation.ann_v2_compare import check, LIMITS


def drawing():
    xy = np.array([[-6000,0],[0,0],[0,6000],[6000,0]],float)
    ends = np.array([[0,1],[1,2],[1,3]])
    road = np.zeros((3,18),'f')
    road[:,0] = 6000
    road[:,11] = 1
    road[1,16] = 1
    road[:,13:15] = (40,2)
    road[:,-1] = [2,1,1]
    turn = np.zeros((2,14),'f')
    turn[:,:2] = [[1,0],[0,1]]
    turn[:,4] = 1
    turn[:,11] = [.2,.6]
    turn[:,-1] = 1
    return dict(xy=xy,ends=ends,centerline=xy[ends].reshape(-1,2),shape_ptr=np.arange(0,7,2),
                road=road,turn=turn,movement=np.array([[0,1],[0,2]]),
                conflicts=np.empty((0,3),int),context=np.zeros((1,9),'f'),
                route=np.zeros((2,9),'f'),paths=np.array([0,1,0,2]),path_ptr=np.array([0,2,4]))


def test_cell_ownership_grade_signal_and_static_only():
    x = drawing()
    img = rasterize(x)
    assert img.shape==(16,512,512) and img.dtype==np.float32
    total = np.expm1(img.astype(float)).sum((1,2))
    np.testing.assert_allclose(total[:11],[10000,5000,0,0,5000,15000,1,1,1,0,0],atol=.005)
    assert total[15]==pytest.approx(20000,abs=.01)
    np.testing.assert_allclose(img[11:15,255,256],[40,2,np.log(3),.4])
    np.testing.assert_array_equal(img,rasterize(dict(x,labels=1,city='ignore',halted=2)))
    x['centerline'][:2] = x['centerline'][:2][::-1]
    rev = rasterize(x)
    assert np.expm1(rev[2]).sum()==pytest.approx(5000,abs=.005)
    x['turn'][:,2]=1
    assert np.expm1(rasterize(x)[10]).sum()==pytest.approx(2)


def test_no_signals_and_empty_frame():
    x = drawing()
    x['turn'][:,4] = 0
    assert not rasterize(x)[13:15].any()
    x['xy'] += 20000
    x['centerline'] += 20000
    assert not rasterize(x).any()


def test_diagonal_frame_and_densification():
    x = drawing()
    x['centerline'] = np.array([[-6000,-6000],[6000,6000],[5000,-5000],[5000,5000],
                               [-5000,-5000],[-5000,5000]],float)
    image = rasterize(x)
    assert np.expm1(image[1]).sum()==pytest.approx(10000*(1+np.sqrt(2)),rel=1e-5)
    assert not image[0].any()
    x['centerline'] = np.insert(x['centerline'],1,[0.,0.],axis=0)
    x['shape_ptr'][1:] += 1
    np.testing.assert_allclose(rasterize(x),image,atol=1e-6)


def test_cnn_stats_batch_equivalence_and_reload(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(71)
    items = []
    for i in range(8):
        x = drawing()
        x['road'][:,13] += i
        items.append(prepare(x,raster=sparse(x)))
    class Fake:
        def examples(self,i,kind):
            for x in items:
                yield x,np.full((4,2),.4,'f'),None
    stats = statistics(items[:1])
    image = rasterize(drawing()).astype(float)
    np.testing.assert_allclose(stats['raster'][0],image.mean((1,2)),atol=1e-7)
    assert stats['raster'][1,2]==1
    model = Predictor('cnn',stats)
    assert sum(p.numel() for p in model.parameters())==216514
    ds = Fake()
    cache = BatchCache(ds,'cnn','cpu')
    errors = check(ds,0,model,cache,'cpu')
    assert all(errors[k]<=v for k,v in LIMITS.items()),errors
    batch=cache.get(0)[0][1]
    with torch.no_grad():
        p=forward(model,batch)[0]
        assert p.shape==(2,4,2)
        path=tmp_path/'model.pt'
        checkpoint(path,dict(identity=dict(kind='cnn'),model=model.state_dict()))
        model=restore(path,'cpu')
        torch.testing.assert_close(model(tensors(items[0],'cpu','cnn'))[0],p[0],atol=1e-6,rtol=1e-5)


def test_contract(tmp_path):
    (tmp_path/'manifest.json').write_text('{}')
    spec=experiment(tmp_path,False,100,.001)
    assert tuple(spec['candidates'])==PRIMARY==('mean','directness','ridge','trees','dense','cnn','road','route')
    assert 'ann_v2_raster' in spec['code']
    assert spec==json.loads(json.dumps(spec))


def test_matched_path_pairs():
    def case(paths):
        x=drawing()
        x.update(road=np.zeros((5,18),'f'),turn=np.zeros((4,14),'f'),
                 movement=np.array([[0,2],[1,2],[2,3],[2,4]]),
                 paths=np.array(paths).ravel(),path_ptr=np.array([0,3,6]))
        x['road'][:,1:6]=np.eye(5)
        x['road'][:,0]=1
        x['road'][:,-1]=np.bincount(x['paths'])
        x['turn'][:,-1]=1
        x['route'][:]=[.8,1,0,0,1,.9,2,.8,1]
        x['context'][:]=[1,np.log(4000),0,0,0,1,1,1/3,2/9]
        return prepare(x)
    paths=[[0,2,3],[1,2,4]]
    cases=[case(paths),case([[0,2,4],[1,2,3]]),case(paths[::-1])]
    for kind in ('road','route'):
        torch.manual_seed(71)
        model=Predictor(kind,{k:np.stack([np.zeros(d,'f'),np.ones(d,'f')]) for k,d in DIMS.items()})
        a,b,c=[tensors(x,'cpu',kind) for x in cases]
        if kind=='road':
            assert torch.equal(model(a)[0],model(b)[0])
        else:
            h=model.road(a['road'])
            v=[model.encode_routes(x,h) for x in (a,b,c)]
            assert (v[0]-v[1]).abs().max()>1e-6
            torch.testing.assert_close(v[0],v[2])
            assert not model.encode_routes({},h).any()


def test_new_selection_rejects_incomplete_comparisons(tmp_path):
    from atlus.simulation.evaluate_v2 import evaluate
    with pytest.raises(ValueError,match='all eight'):
        evaluate(tmp_path,tmp_path,PRIMARY[:-1])


def test_feature_only_endpoint_and_batched_prediction(tmp_path):
    from atlus.simulation.ann_v2_bundle import POLICIES,SHARED
    from atlus.simulation.ann_v2_train import static_inputs,predict_map
    torch.set_num_threads(1)
    raw = drawing()
    raw.update(turn_ptr=np.array([0,1,2]),turns=np.arange(2))
    fields = {k:raw[k] for k in SHARED}
    fields.update({p+k:v for p in POLICIES for k,v in raw.items() if k not in SHARED})
    np.savez(tmp_path/'x.npz',**fields)
    for kind in ('dense','cnn'):
        items = list(static_inputs(tmp_path,kind))
        model = Predictor(kind,statistics(items))
        with torch.no_grad():
            expected = torch.stack([model(tensors(x,'cpu',kind))[0] for x in items])
        got = predict_map(model,items,'cpu')
        torch.testing.assert_close(got,expected,atol=1e-6,rtol=1e-5)
        assert not got.requires_grad and got.shape==(8,4,2)


def test_colab_staging_requires_checked_source_and_all_jobs(tmp_path):
    from atlus.simulation.ann_v2_r1_cli import stage,digest
    from atlus.simulation.ann_v2_colab import program
    import zipfile
    path=tmp_path/'inbound-v2.zip'
    with zipfile.ZipFile(path,'w') as z:
        for name,body in program().items():
            z.writestr(name,body)
    checksum=tmp_path/'inbound-v2.zip.sha256'
    checksum.write_text(digest(path))
    stage(tmp_path)
    job=tmp_path/'transfer'
    tasks=json.loads((job/'jobs.json').read_text())
    assert len(tasks)==61 and sum(n for _,n in tasks)==80
    assert ['cnn-2-s71',1] in tasks
    assert "execute(data,out,['cnn'],[2],[71])" in (job/'cnn-2-s71.py').read_text()
    assert all((job/(name+'.py')).is_file() for name,_ in tasks)
    checksum.write_text('bad')
    with pytest.raises(ValueError,match='Damaged'):
        stage(tmp_path)
