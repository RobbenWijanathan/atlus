import json
from pathlib import Path
import shutil

import pytest

from atlus.simulation.ann_v2_r2_resume import remote_queue, recovery_point, sync, digest, send_parts
from atlus.simulation.ann_v2_r2_colab import check_archive, remaining


def test_resume_after_offline_host_and_lost_runtime(tmp_path):
    host,remote,new = [tmp_path/x for x in ('host','remote','new')]
    spec = {'epochs':100}
    task = 'r2_11-f1-s71'
    plan = dict(experiment=spec,jobs=[task])
    host.mkdir()
    for root in (remote,new):
        (root/'out'/task).mkdir(parents=True)
        (root/'out/experiment.json').write_text(json.dumps(spec))
    def transfer(root):
        sync(host,plan,json.loads((root/'progress.json').read_bytes()),
             lambda name,dest:shutil.copyfile(root/name,dest),check_archive)
    def interrupted(name,save):
        p = remote/'out'/name/'resume.pt'
        p.write_bytes(b'saved')
        save(p,5)
        transfer(remote)
        p.write_bytes(b'unsynced')
        save(p,10)
        raise ConnectionError()
    with pytest.raises(ConnectionError):
        remote_queue(remote,remote/'out',spec,[task],interrupted,{})
    path,info = recovery_point(host,task,spec)
    assert info['epoch']==5 and path.read_bytes()==b'saved'
    shutil.copyfile(path,new/(task+'.bin'))
    def finish(name,save):
        f = new/'out'/name
        assert (f/'resume.pt').read_bytes()==b'saved'
        (f/'oof.npz').write_bytes(b'predictions')
        (f/'fit.json').write_text(json.dumps(dict(identity=dict(spec,kind='r2_11',fold=1,seed=71),
            checkpoint=digest(f/'resume.pt'),predictions=digest(f/'oof.npz'))))
    remote_queue(new,new/'out',spec,[task],finish,{task:info['sha256']})
    transfer(new)
    assert remaining(host,plan)==[]
    transfer(new)
    assert remaining(host,plan)==[]


def test_torn_download_preserves_prior_checkpoint(tmp_path):
    task = 'r2_10-f1-s71'
    plan = dict(experiment={},jobs=[task])
    payload = tmp_path/'data'
    payload.write_bytes(b'hello')
    state = dict(experiment={},done={},active=[task,5,digest(payload)])
    sync(tmp_path,plan,state,lambda name,dest:dest.write_bytes(b'hello'),None)
    state['active'][1] = 10
    with pytest.raises(ValueError):
        sync(tmp_path,plan,state,lambda name,dest:dest.write_bytes(b'he'),None)
    assert recovery_point(tmp_path,task,{})[1]['epoch']==5


def test_parts_preserve_names_and_surface_transfer_errors(tmp_path):
    sent = []
    parts = [f'part{i}' for i in range(48)]
    send_parts(tmp_path,parts,lambda path,name:sent.append((path,name)))
    assert sorted(sent)==sorted((tmp_path/name,name) for name in parts)
    def fail(path,name):
        if name=='part15':
            raise ConnectionError()
    with pytest.raises(ConnectionError):
        send_parts(tmp_path,parts,fail)
