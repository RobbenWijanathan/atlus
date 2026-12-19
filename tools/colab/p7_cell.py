"""Appended to the verified R4C transport prelude at staging."""
def campaign():
    import datetime
    import numpy as np
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    report()
    archive=base/'data.zip'
    with archive.open('wb') as f:
        for name in parts:
            with (root/name).open('rb') as src:
                shutil.copyfileobj(src,f)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Archive digest')
    with zipfile.ZipFile(archive) as z:
        z.extractall(base)
    for rel,digest in restore.items():
        path=root/rel.replace('/','_')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Restore integrity')
        (out/rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(path,out/rel)
    sys.path.insert(0,str(base))
    from p7 import p7_train as tr
    from p7.p7_data import Panel,schedule
    device='cuda'
    report(phase='loading',device=torch.cuda.get_device_name(),torch=str(torch.__version__),
           archive=EXPECTED,precision='FP32')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    panel=Panel(base/'panel')
    maps=tr.cache(panel)
    report(phase='checking',numpy=np.__version__,persistent_drive=Path('/content/drive/MyDrive').is_dir())
    from p7.p7_check import check
    check(panel,maps,'cuda')
    tasks=[x for x in schedule() if x[2] in (2,3)]
    deadline=datetime.datetime(2026,12,19,9,tzinfo=datetime.timezone.utc).timestamp()
    stats={}
    def save(path,state):
        publish(path)
        drive=Path('/content/drive/MyDrive')
        if status['persistent_drive'] and drive.is_dir():
            dest=drive/('atlus-p7-'+EXPECTED[:12])/task
            dest.mkdir(parents=True,exist_ok=True)
            tmp=dest/'saving.tmp'
            shutil.copyfile(path,tmp)
            if tr.sha(tmp)!=tr.sha(path):
                raise IOError('Drive receipt')
            tmp.replace(dest/path.name)
            status['drive_receipt']=task+'/'+path.name
        times=state['seconds']
        if times:
            stats.setdefault(task,[]).extend(times[len(stats.get(task,[])):])
        updates={}
        if times:
            updates.update(seconds=times[-1],p50=float(np.median(times)),p90=float(np.percentile(times,90)),
                           stop=state['score'],best=state['best'],train=state['passes'][-1]['train'],norms=state['passes'][-1]['norms'],components=state['passes'][-1]['components'])
        report(epoch=state['epoch'],step=state['step'],peak=torch.cuda.max_memory_allocated(),
               forecast_seconds=forecast(),**updates)
        if time.time()>=deadline:
            raise TimeoutError('Saturday model freeze reached')
    def forecast():
        estimates=[]
        for q in [.5,.9]:
            total=0
            for t,k,f,s in tasks:
                key=f'{t}{k}{f}-{s}'
                if key in status['finished'] or key in status.get('skipped',[]):
                    continue
                prior=[np.quantile(v,q)/len(panel.split(int(a[2]))[0]) for a,v in stats.items()
                       if a[1]==k and v]
                rate=max(prior) if prior else {'G':.012,'L':.038,'Q':.038}[k]
                passes=40 if q==.5 else 80
                total+=rate*len(panel.split(f)[0])*max(0,passes-len(stats.get(key,[])))
            estimates.append(round(total))
        return estimates
    for tier,kind,fold,seed in tasks:
        task=f'{tier}{kind}{fold}-{seed}'
        if time.time()>=deadline:
            raise TimeoutError('Saturday model freeze reached')
        torch.cuda.reset_peak_memory_stats()
        report(phase='training',task=task,epoch=0,step=0,stop=None,best=0,forecast_seconds=forecast())
        folder=tr.fit(panel,maps,out,tier,kind,fold,seed,device,save)
        # Restored finished fits must also appear in the new status manifest.
        publish(max(p for p in folder.glob('*.pt') if tr.sha(p)==p.stem.split('-')[-1]))
        publish(folder/'history.json')
        if fold:
            publish(folder/'predictions.npz')
        status['finished'].append(task)
        report(forecast_seconds=forecast())
    report(phase='complete')


try:
    campaign()
except BaseException:
    report(phase='failed',error=traceback.format_exc()[-1800:])
    raise
