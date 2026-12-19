"""Runs in the Colab kernel. The launcher supplies parts and restore."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
import zipfile

root=next(p for p in (Path('/content'),Path.cwd(),Path('/')) if (p/parts[0]).exists())
base=Path('/content/atlus-r4c')
base.mkdir(exist_ok=True)
out=base/'screen'
out.mkdir(exist_ok=True)
status=dict(phase='verify',files={},started=time.time(),finished=[])


def report(**change):
    status.update(change,updated=time.time())
    tmp=root/'status.tmp'
    tmp.write_text(json.dumps(status))
    tmp.replace(root/'status.json')


def publish(p):
    rel=p.relative_to(out).as_posix()
    dst=root/rel.replace('/','_')
    tmp=dst.with_suffix('.part')
    shutil.copyfile(p,tmp)
    tmp.replace(dst)
    if p.suffix=='.pt':
        for old in list(status['files']):
            if old.startswith(p.parent.name+'/') and old.endswith('.pt'):
                del status['files'][old]
    status['files'][rel]=hashlib.sha256(dst.read_bytes()).hexdigest()


def campaign():
    report()
    archive=base/'data.zip'
    with archive.open('wb') as f:
        for part in parts:
            with (root/part).open('rb') as src:
                shutil.copyfileobj(src,f)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!='28fc46c08e1bc5dfd7ef4be4516025a750c01ec534339436494eab7630bc6470':
        raise ValueError('Corrupt transfer')
    with zipfile.ZipFile(archive) as z:
        z.extractall(base)
    for rel,digest in restore.items():
        file=root/rel.replace('/','_')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError('Restore verification')
        (out/rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(file,out/rel)
    sys.path.insert(0,str(base))
    import torch
    from r4b import r4b_train as tr, r4b_smoke as smoke, r4b_evaluate as ev
    report(phase='GPU recovery test',device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    panel=tr.Panel(base/'panel')
    smoke.check(panel,'cuda')
    original=tr.save
    original_step=tr.step
    def save(folder,model,opt,state):
        original(folder,model,opt,state)
        file=max(folder.glob('*.pt'))
        publish(file)
        report(epoch=len(state['train']),peak=state['peak'][-1],seconds=state['seconds'][-1])
    def step(*args,**kw):
        result=original_step(*args,**kw)
        if time.time()-status['updated']>40 or status['steps']==0:
            report(steps=status['steps']+1)
        else:
            status['steps']+=1
        return result
    tr.save=save
    tr.step=step
    for fold in (1,2,3):
        for kind in ('V','G'):
            task=f'{kind}{fold}-71'
            folder=out/task
            report(phase='training',task=task,epoch=0,steps=0)
            tr.train(panel,folder,kind,fold,71,'cuda')
            for n in ('history.json','predictions.npz'):
                publish(folder/n)
            status['finished'].append(task)
            report()
    sys.argv=['evaluate','--root',str(base/'panel'),'--output',str(out)]
    ev.main()
    publish(out/'comparison.json')
    report(phase='complete')


try:
    campaign()
except BaseException:
    report(phase='failed',error=traceback.format_exc()[-1800:])
    raise
