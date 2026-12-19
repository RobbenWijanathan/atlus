"""Offline diagnostic for R3. Reads development data and verified fits only."""
import io
import json
import zipfile

import numpy as np
import torch

from atlus.simulation.ann_v2_bundle import POLICIES, average, open_bundle
from atlus.simulation.ann_v2_r3_colab import BASE, DATA, REPORT, digest, saved
from atlus.simulation.ann_v2_r3_models import predict_map
from atlus.simulation.ann_v2_r3_train import resume, policies
from atlus.simulation.evaluate_v2 import group_means


def replay():
    torch.set_num_threads(2)
    root = BASE/'returned'
    plan = json.loads((BASE/'transfer/plan.json').read_bytes())
    records = saved(root, plan)
    rows = open_bundle(DATA)
    assert digest(DATA/'manifest.json') == plan['experiment']['manifest']
    models = {}
    for seed in (71,72,73):
        task = f'r3_graph-f1-s{seed}'
        assert task in records
        with zipfile.ZipFile(root/(task+'.zip')) as archive:
            final = archive.read(task+'/resume.pt')
        for j in (25,100):
            path = root/f'{task}-epoch{j}.bin'
            if j==25 and not path.exists():
                continue
            source = path if j==25 else io.BytesIO(final)
            ident = dict(plan['experiment'],kind='r3_graph',fold=1,seed=seed)
            model,_,_,epoch,_ = resume(source,ident,'cpu')
            assert epoch==j
            models[seed,j] = model,[]
            print(seed,j,digest(path) if j==25 else 'verified archive',flush=True)
    for i,row in enumerate(rows):
        folder = DATA/row['city']
        with np.load(folder/'y.npz') as f:
            labels = f['labels']
        y = average(labels)
        actual = labels[:,3,:,0,0].astype(float).mean()
        x = list(policies(folder,'graph'))
        for model,output in models.values():
            p = predict_map(model,x,4).numpy().astype(float)
            mse = ((p-y)**2).mean((0,1))
            output.append([100*(p[:,3,0].mean()-actual),mse[0]+.1*mse[1],mse[0],mse[1]])
        if i%20==19:
            print('processed',i+1,flush=True)
    test = np.array([r['fold']==1 for r in rows])
    groups = np.array([r['group'] for r in rows])
    for (seed,j),(_,output) in models.items():
        data = np.asarray(output)
        if j==100:
            np.testing.assert_allclose(data[test,0],records[f'r3_graph-f1-s{seed}']['errors'],atol=.002)
        for split,mask in [('train',~test),('held_out',test)]:
            a = data[mask].copy()
            a[:,0] **= 2
            b = group_means(a,groups[mask]).mean(0)
            print(seed,j,split,'RMSE loss serviceMSE riskMSE',round(np.sqrt(b[0]),3),b[1:].round(6))


def probe_lengths():
    rows=open_bundle(DATA)
    lens=[];R=[];reg=[];share=[]
    for r in rows:
        with np.load(DATA/r['city']/'x.npz') as z:
            a=np.concatenate([np.diff(z[p+'path_ptr']) for p in POLICIES])
            a=a[a>0]
            lens.append(a)
            share.append(np.mean(a>4))
            mid=z['xy'][z['ends']].mean(1)
            c=np.clip(np.floor((mid+5000)/1250)+1,0,9)
            _,counts=np.unique(c[:,0]+10*c[:,1],return_counts=True)
            reg.append(counts.max());R.append(len(mid))
    for a in (R,np.concatenate(lens),share,reg):
        print(np.percentile(a,[0,25,50,75,100]))
    print('total',len(np.concatenate(lens)),(np.concatenate(lens)>4).mean())


def matched_errors():
    p=json.loads((BASE/'transfer/plan.json').read_bytes())
    r=saved(BASE/'returned',p)
    rows=open_bundle(DATA)
    ref_path = BASE.parent/'r2/reference.npz'
    design = REPORT/'ann_v2_r3_design.json'
    assert digest(design)==p['experiment']['design']
    assert digest(ref_path)==json.loads(design.read_bytes())['sha256']['r1_reference']
    ref=np.load(ref_path)
    def metrics(v):
        return np.round([np.mean(v**2)**.5,np.mean(abs(v)),np.mean(v),sum(abs(v)<=5)],3)
    print('Rows: trees, CNN, R1 road, R3 vision, R3 graph. Columns: RMSE, MAE, bias, within 5')
    full=[]
    for fold in [1,2]:
        idx=[i for i,row in enumerate(rows) if row['fold']==fold]
        assert len(idx)==len(set(rows[i]['group'] for i in idx))
        y=np.stack([np.load(DATA/rows[i]['city']/'y.npz')['labels'] for i in idx])[:,:,3,:,0,0].mean((1,2))*100
        a=[ref[k].astype(float).mean(0)[idx,:,3,0].mean(1)*100-y for k in ['trees','cnn','road']]
        for k in ['vision','graph']:
            v=np.array([r[f'r3_{k}-f{fold}-s{s}']['errors'] for s in [71,72,73]])
            print(k,'seeds RMSE',np.sqrt((v*v).mean(1)).round(3))
            a.append(v.mean(0))
        full.append(a)
        print(fold,np.stack([metrics(x) for x in a]))
    a=np.concatenate(full,axis=1)
    print('joint',np.stack([metrics(x) for x in a]))
    assert a.shape == (5,39)
    ix=np.random.default_rng(41).integers(39,size=(10000,39))
    m=np.sqrt((a[:,ix]**2).mean(-1))
    for i,j in [(3,0),(4,0),(3,1),(4,3),(4,2)]:
        print(i,j,np.percentile(m[i]-m[j],[2.5,97.5]).round(2),sum(abs(a[i])>abs(a[j])))


if __name__ == '__main__':
    import argparse
    modes = {'replay': replay, 'probes': probe_lengths, 'compare': matched_errors}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=modes)
    modes[parser.parse_args().mode]()
