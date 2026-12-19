"""Appended to the verified R4C transport prelude at staging."""
def campaign():
    import datetime
    import numpy as np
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
    from p5 import r4p5_train as tr
    from p5.r4p5_data import Panel,schedule
    device='cuda'
    report(phase='loading',device=torch.cuda.get_device_name(),torch=str(torch.__version__),
           archive=EXPECTED,precision='FP32')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    panel=Panel(base/'panel')
    maps=tr.cache(panel)
    tasks=schedule('NCG')
    deadline=datetime.datetime(2026,12,19,9,tzinfo=datetime.timezone.utc).timestamp()
    stats={}
    def save(path,state):
        publish(path)
        times=state['seconds']
        if times:
            stats.setdefault(task,[]).extend(times[len(stats.get(task,[])):])
        updates={}
        if times:
            updates.update(seconds=times[-1],p50=float(np.median(times)),p90=float(np.percentile(times,90)),
                           stop=state['score'],best=state['best'],train=state['passes'][-1]['train'])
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
                if key in status['finished']:
                    continue
                prior=[np.quantile(v,q)/len(panel.split(int(a[2]))[0]) for a,v in stats.items()
                       if a[1]==k and v]
                rate=max(prior) if prior else {'N':.003,'C':.021,'G':.050}[k]
                total+=rate*len(panel.split(f)[0])*max(0,64-len(stats.get(key,[])))
            estimates.append(round(total))
        return estimates
    drop_second=False
    only_b=False
    for tier,kind,fold,seed in tasks:
        task=f'{tier}{kind}{fold}-{seed}'
        if time.time()>=deadline:
            raise TimeoutError('Saturday model freeze reached')
        if fold==0 and task=='BN0-71':
            p90=forecast()[1]
            drop_second=time.time()+p90>=deadline
            only_b=time.time()+p90/2>=deadline
        if (drop_second and seed==173) or (only_b and tier=='A' and fold==0):
            status.setdefault('skipped',[]).append(task)
            continue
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
