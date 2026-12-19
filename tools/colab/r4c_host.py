"""Headless Colab job, one autonomous cell. Mirror verified saves to the local project."""
import hashlib
import json
from pathlib import Path
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from colab_cli.cli import app
from colab_cli.commands import files, execution, session
from colab_cli.common import state

job,root=Path('/job'),Path('/returned')
name='atlus-r4c-28fc46c08e1b'
tasks=[k+str(i)+'-71' for i in (1,2,3) for k in 'VG']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def client():
    return files.ContentsClient(state.get_session(name))


def put(file,remote):
    for i in range(8):
        try:
            client().upload(str(file),remote)
            return
        except Exception as e:
            print('Retry',remote,type(e).__name__,flush=True)
            if i==7:
                raise
            time.sleep(min(60,3*2**i))


def read():
    tmp=root/'status.tmp'
    try:
        client().download('status.json',str(tmp))
    except FileNotFoundError:
        return None
    result=json.loads(tmp.read_bytes())
    tmp.replace(root/'progress.json')
    return result


def sync(status):
    for rel,digest in status['files'].items():
        path=root/rel
        if path.resolve().is_relative_to(root) and (rel=='comparison.json' or
                (path.parent.name in tasks and path.suffix in ('.pt','.npz','.json'))):
            if path.exists() and sha(path)==digest:
                continue
            path.parent.mkdir(exist_ok=True)
            tmp=path.with_suffix('.tmp')
            client().download(path.parent.name+'_'+path.name if '/' in rel else rel,str(tmp))
            if sha(tmp)!=digest:
                raise IOError('Sync digest')
            tmp.replace(path)
            print('Verified',rel,flush=True)
        else:
            raise ValueError('Unexpected result path')


def submit():
    parts=sorted(job.glob('part*.bin'))
    plan=json.loads((job/'parts.json').read_text())
    if len(parts)!=len(plan) or any(sha(p)!=plan[p.name] for p in parts):
        raise ValueError('Archive parts')
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(lambda p:put(p,p.name),parts),1):
            if i%5==0 or i==len(parts):
                print('Uploaded',i,len(parts),flush=True)
    restore={}
    for task in tasks:
        folder=root/task
        for p in sorted(folder.glob('*.pt'),reverse=True):
            if sha(p)==p.stem.split('-')[-1]:
                put(p,task+'_'+p.name)
                restore[task+'/'+p.name]=sha(p)
                break
    file=root/'dispatch.py'
    file.write_text(f'parts={list(plan)!r}\nrestore={restore!r}\n'+(job/'cell.py').read_text())
    def execute():
        try:
            execution.exec_command(session=name,file=str(file),timeout=43200)
        except BaseException as e:
            print('Cell connection ended',type(e).__name__,flush=True)
    threading.Thread(target=execute,daemon=True).start()
    print('Dispatched',flush=True)


def run():
    if any((root/k).exists() for k in ('hold.json','complete.json')):
        return
    app(args=['sessions'],standalone_mode=False)
    status=None
    if state.get_session(name,ignore_missing_session=True) is None:
        gpu='T4' if (root/'use-t4').exists() else 'L4'
        if app(args=['new','--gpu',gpu,'--session',name],standalone_mode=False):
            raise RuntimeError('Allocation declined')
    else:
        status=read()
    if not status:
        submit()
    fails=0
    while True:
        try:
            status=read()
            if status:
                sync(status)
                if status['phase'] in ('failed','complete'):
                    session.stop(session=name)
                    (root/('complete.json' if status['phase']=='complete' else 'hold.json')).write_text(json.dumps(status))
                    return
                print(status['phase'],status.get('task'),status.get('epoch'),flush=True)
            fails=0
        except Exception as e:
            fails+=1
            print('Polling retry',type(e).__name__,flush=True)
            if fails>=8:
                raise
        time.sleep(25)


if __name__=='__main__':
    run()
