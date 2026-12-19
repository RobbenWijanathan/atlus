"""Interrupted Colab runs must preserve unrelated completed groups."""
import json
import zipfile
import pytest

from atlus.simulation.ann_v2_r1_cli import recovery,digest,fit_names,restore_script

SPEC=dict(candidates=['mean','directness','ridge','trees','dense','cnn','road','route'],
          splits=5,seeds=[71,72,73],manifest='fixture')
JOBS=[['references',20],['dense-1',3],['cnn-1',3]]


def group(path,task,mislabel=None):
    path.mkdir(exist_ok=True)
    (path/'r1-qualified.json').write_text(json.dumps(dict(passed=True,experiment=SPEC)))
    file=path/(task+'.zip')
    blob=path/'fixture'
    blob.write_bytes(b'test')
    with zipfile.ZipFile(file,'w') as z:
        z.writestr('experiment.json',json.dumps(SPEC))
        for name in fit_names(mislabel or task,SPEC):
            kind,fold,seed=name.split('-')
            identity=dict(SPEC,kind=kind,fold=int(fold[1:]),seed=int(seed[1:]))
            meta=dict(identity=identity,predictions=digest(blob),checkpoint=digest(blob))
            z.writestr(name+'/fit.json',json.dumps(meta))
            z.write(blob,name+'/oof.npz')
            if identity['seed']:
                z.write(blob,name+'/resume.pt')
    file.with_suffix('.sha256').write_text(digest(file))


def test_recovery_across_sessions_with_partial_group(tmp_path):
    prior=tmp_path/'returned'
    group(prior,'references')
    group(prior/'continued-first','dense-1')
    (prior/'cnn-1.zip.partial').write_bytes(b'interrupted')
    bundle=tmp_path/'prior.bin'
    done,spec=recovery(prior,JOBS,bundle)
    assert done=={'references','dense-1'} and spec==SPEC
    controls=dict(root=tmp_path,out=tmp_path,data=None,experiment=lambda *args:SPEC,
                  digest=digest,json=json,zipfile=zipfile)
    exec(restore_script(digest(bundle)),controls)
    restored=tmp_path/'development'
    assert len(list(restored.glob('*/oof.npz')))==23
    assert not list(restored.glob('*/*.pt'))
    with pytest.raises(ValueError,match='transfer mismatch'):
        exec(restore_script('bad'),controls)


def test_recovery_rejects_wrong_fold_or_modified_archive(tmp_path):
    prior=tmp_path/'returned'
    group(prior,'dense-1','dense-2')
    with pytest.raises(ValueError,match='Unexpected folds'):
        recovery(prior,JOBS,tmp_path/'bad.bin')
    (prior/'dense-1.zip').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum mismatch'):
        recovery(prior,JOBS,tmp_path/'bad.bin')


def test_interrupted_job_reconnects_without_switching_session(monkeypatch):
    from atlus.simulation import ann_v2_r1_cli as cli
    from unittest.mock import Mock,call
    wait=Mock()
    monkeypatch.setattr(cli.time,'sleep',wait)
    cmd=Mock(side_effect=[RuntimeError('Connection was lost.'),TimeoutError(),42])
    assert cli.retry_connection(cmd,session='same',file='cnn-4-s71.py')==42
    assert cmd.call_args_list==[call(session='same',file='cnn-4-s71.py')]*3
    assert wait.call_args_list==[call(10),call(20)]
    bad=Mock(side_effect=ValueError('Changed fit'))
    with pytest.raises(ValueError,match='Changed fit'):
        cli.retry_connection(bad)
    assert bad.call_count==1


def test_mixed_granularity_restart(tmp_path):
    prior=tmp_path/'returned'
    group(prior,'cnn-1')
    group(prior/'continued-next','cnn-2-s71')
    jobs=[['cnn-1',3],['cnn-2-s71',1],['cnn-2-s72',1],['cnn-2-s73',1]]
    done,_=recovery(prior,jobs,tmp_path/'ok.bin')
    assert done=={'cnn-1','cnn-2-s71'}
    assert [name for name,_ in jobs if name not in done]==['cnn-2-s72','cnn-2-s73']
    group(prior/'continued-next','cnn-2-s72','cnn-2-s73')
    with pytest.raises(ValueError,match='Unexpected folds'):
        recovery(prior,jobs,tmp_path/'bad.bin')
