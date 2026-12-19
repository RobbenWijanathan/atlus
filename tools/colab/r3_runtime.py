"""R3 only. Run inside the encrypted CLI wrapper with the immutable job mounted."""
import json
import runpy
import sys
from pathlib import Path

from colab_cli.cli import app
from colab_cli.commands import files, session
from colab_cli.common import state

job,root=Path('/job'),Path('/returned')
sys.path.insert(0,str(job))
from resume import sync, digest

plan=json.loads((job/'plan.json').read_bytes())
if any(digest(job/n)!=h for n,h in plan['hashes'].items()):
    raise ValueError('Changed package')
name='atlus-v2-r3-'+plan.get('runtime',digest(job/'plan.json')[:12])
runner=runpy.run_path(str(job/'run.py'),run_name='r3_host')
verified=runner['saved'](root,plan)
if plan['jobs'][0] not in verified or (root/'complete.json').exists() or (root/'hold.json').exists():
    raise RuntimeError('Expected a verified first fit and unfinished queue')
app(args=['sessions'],standalone_mode=False)
active=state.get_session(name,ignore_missing_session=True)
if sys.argv[1]=='release-r3':
    if active is None:
        raise RuntimeError('R3 is already offline')
    client=files.ContentsClient(active)
    def fetch(remote,path):
        client.download(remote,str(path))
    fetch('progress.json',root/'before-release.json')
    status=json.loads((root/'before-release.json').read_bytes())
    if status['device']!='Tesla T4' or status['finished'] or status['phase']=='failed':
        raise RuntimeError('Refusing unexpected session')
    sync(root,plan,status,fetch,runner['check'])
    print('Verified before T4 release',status['current'],status.get('epoch'),flush=True)
    session.stop(session=name)
elif sys.argv[1]=='run-l4':
    if active is None:
        result=app(args=['new','--gpu','L4','--session',name],standalone_mode=False)
        if result:
            raise RuntimeError('L4 allocation declined')
    runner['run']()
else:
    raise ValueError('Unknown action')
