import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

pytest.importorskip('torch')
from atlus.simulation.ann_v2_bundle import POLICIES
from atlus.simulation.ann_v2_r2_resume import sync, recovery_point
from atlus.simulation.ann_v2_r3_colab import cell_source
from atlus.simulation.ann_v2_r3_gpu import grid, decision
from atlus.simulation.ann_v2_r3_results import contrasts, read_prediction
from atlus.simulation import ann_v2_r3_sumo as local


def test_dispatch_syntax_and_restore(tmp_path):
    tasks=list(grid())
    assert len(tasks)==30
    (tmp_path/'queue.py').write_text('received=(tasks,restore,prior)\n')
    prior={tasks[0]:dict(errors=[-2.5],seconds=123)}
    restore={tasks[1]:'sha'}
    ns={}
    exec(cell_source(tmp_path,tasks[1:],restore,prior),ns)
    assert ns['received']==(tasks[1:],restore,prior)
    (tmp_path/'queue.py').write_text('invalid !\n')
    with pytest.raises(SyntaxError):
        cell_source(tmp_path,[],{},{})


def test_interrupted_checkpoint_retains_previous(tmp_path):
    task=next(iter(grid()))
    plan=dict(experiment={'code':'A'},jobs=[task])
    state=dict(experiment=plan['experiment'],done={})
    def save(epoch,data,expected):
        state['active']=[task,epoch,hashlib.sha256(expected).hexdigest()]
        sync(tmp_path,plan,state,lambda name,p:p.write_bytes(data),None)
    save(5,b'first',b'first')
    with pytest.raises(ValueError,match='Incomplete checkpoint'):
        save(10,b'brok',b'broken')
    assert recovery_point(tmp_path,task,plan['experiment'])[1]['epoch']==5
    save(10,b'second',b'second')
    name,info=recovery_point(tmp_path,task,plan['experiment'])
    assert info['epoch']==10
    with pytest.raises(ValueError,match='Foreign'):
        recovery_point(tmp_path,task,{'code':'B'})
    name.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Damaged'):
        recovery_point(tmp_path,task,plan['experiment'])


def test_sumo_cache_quarantines_incomplete(tmp_path,monkeypatch):
    monkeypatch.setattr(local,'OUT',tmp_path)
    for p in ('done','errors'):
        (tmp_path/p).mkdir()
    row={'case':'a|b'}
    path=tmp_path/'done/a--b.zip'
    path.write_bytes(b'partial')
    assert local.cached(row) is None and not path.exists()
    assert len(list((tmp_path/'errors').iterdir()))==1
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('result.json',json.dumps(dict(case=row,counts=dict(arrived=4000),points=65)))
        archive.writestr('outcomes.csv','id,status')
    assert local.cached(row)['points']==65


def test_futility_uses_complete_ensembles_and_equal_groups():
    rows=[dict(fold=1,group=g) for g in ('A','A','B')]
    records={f'r3_graph-f1-s{s}':dict(errors=[100,-100,e],seconds=12)
             for s,e in ((71,30),(72,-30))}
    assert decision(rows,records,'graph',9)['groups']==0
    records['r3_graph-f1-s73']=dict(errors=[100,-100,0],seconds=12)
    result=decision(rows,records,'graph',9)
    assert result['groups']==2 and result['bound']==pytest.approx((10000/96)**.5)
    assert result['reason']=='futility'
    assert not decision(rows,records,'vision',9)['reason']


def test_unpaired_outcomes_are_never_counted():
    records={}
    for bank in (1,2):
        for policy in POLICIES:
            key=str(bank)+policy
            shared=dict(population='city',parent='a',policy=policy,bank=bank,
                        bank_sha256='same',driver=10,fold='3',parent_case=key)
            records[key]=dict(case=dict(shared,edit='parent'),points=60)
            records[key+'e']=dict(case=dict(shared,edit='removal'),points=60-bank)
    assert contrasts(records)['city'][0]['change_points']==-1.5
    records[key]['case']['driver']=11
    with pytest.raises(ValueError,match='Unmatched'):
        contrasts(records)
    del records[key]
    assert not contrasts(records)['city']


def test_prediction_fold_order(tmp_path):
    buf=io.BytesIO()
    np.savez(buf,indices=[1,5],pred=np.ones((2,8,4,2)))
    archive=tmp_path/'fit.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('job/oof.npz',buf.getvalue())
    assert read_prediction(archive,'job',[1,5]).shape==(2,8,4,2)
    with pytest.raises(ValueError,match='indices'):
        read_prediction(archive,'job',[5,1])
