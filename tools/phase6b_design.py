"""Phase 6B design audit. Run from atlus-surrogate. No learning or reserve reads."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t

ROOT = Path('dataset/outputs')
A = ROOT/'r4p6a'
report = Path('dataset/reports/mobility_data_pilot/r4_phase6b_evidence.json')


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def mean_group(pairs):
    groups = defaultdict(list)
    for name, val in pairs:
        groups[name].append(val)
    return np.mean([np.mean(v,0) for v in groups.values()],0).tolist()


def audit():
    release = json.loads((A/'release.json').read_bytes())
    assert digest(A/'development.zip') == release['archive']
    with zipfile.ZipFile(A/'development.zip') as z:
        raw = z.read('panel/index.json')
        assert hashlib.sha256(raw).hexdigest()==release['signature']
        panel = json.loads(raw)
        scores = json.loads(z.read('verified.json'))
    rows = panel['rows']
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    assert len(rows)==1101 and len(scores)==3288
    ids=Counter(h for r in rows for bank in r['bank_ids'] for h in bank)
    assert ids==Counter(scores.keys())
    assert all(r['profile']==(r['rate']==2000 and r['work']=='inbound' and r['rule']=='PFA') for r in rows)
    for fold in range(3):
        roles=defaultdict(set)
        for r in rows:
            roles[r['group']].add(r['roles'][fold])
        assert all(len(a)==1 for a in roles.values())
    assert all(r['roles'].count('assess')==1 for r in rows)
    rng=np.random.default_rng(61001)
    e=rng.normal(size=(4096,2,2))
    d=e[:,0]-e[:,1]
    lhs=np.square(e.mean(1)).sum(1)+np.square(d/np.sqrt(2)).sum(1)
    rhs=np.square(e).sum(2).mean(1)+np.square(d).sum(1)/4
    np.testing.assert_allclose(lhs,rhs,rtol=1e-12,atol=1e-12)
    q=rng.random((4096,1))
    z=(rng.random((4096,4))<.12).astype(float)
    y=z.mean(1,keepdims=True)
    np.testing.assert_allclose(np.square(q-z).mean(1,keepdims=True),np.square(q-y)+y*(1-y))
    paths = {}
    static = {}
    sizes = []
    for r in rows:
        k = r['key']
        path = (ROOT/'r4d'/r['group']/str(r['width'])/'2000.npz' if r['real']
                else ROOT/'r4b/features'/(k+'.npz'))
        file = A/'panel/maps'/(k+'.npz')
        assert digest(file)==panel['files'][k]
        with np.load(file) as a,np.load(path) as b:
            for field in ('src','dst'):
                np.testing.assert_array_equal(a[field],b[field])
            np.testing.assert_allclose(a['common'],b['common'],atol=2e-5,rtol=2e-6)
            np.testing.assert_allclose(a['arc'],b['arc'][:,np.r_[0:5,6:23]],atol=2e-5,rtol=2e-6)
            np.testing.assert_allclose(a['edge'],b['edge'][:,:6],atol=2e-5,rtol=2e-6)
            np.testing.assert_array_equal(a['return_kind']>0,a['edge'][:,2]>0)
            static[k]=100*float(b['common'][0])
            f = b['flow']
            assert f.shape==(len(a['arc']),) and np.isfinite(f).all() and min(f)>=0
            np.testing.assert_allclose(f,b['arc'][:,-1])
            assert b['image'].shape==(len(b['pixel']),32)
            assert np.all(np.isfinite(b['image']))
            assert np.all(np.isfinite(b['edge']))
            sizes.append((len(f),len(a['edge']),len(b['pixel'])))
        paths[k]=digest(path)
    lock=A/'phase6b_static_hashes.json'
    data=json.dumps(paths,sort_keys=True)
    if lock.exists() and lock.read_text()!=data:
        raise ValueError('Static input drift')
    lock.write_text(data)
    out=dict(archive=release['archive'],maps=len(paths),cache_manifest=digest(lock),
             max_arc_turn_pixel=np.max(sizes,0).tolist())
    for real,name in [(True,'real'),(False,'synthetic')]:
        primary=[r for r in rows if r['real']==real and r['profile']]
        values,risks=[],[]
        ref=[]
        positives=[]
        for r in primary:
            x=np.array([[[scores[h][field] for field in ('points','completion')] for h in load]
                        for load in r['bank_ids']])
            np.testing.assert_allclose(x.mean(1),np.asarray(r['y'])*100)
            severe=x[0,:,1]-x[1,:,1]>=10-1e-9
            stall=[scores[h]['state']=='standstill' for h in r['bank_ids'][1]]
            ref.append((r['group'],np.abs(x[:,:,0].mean(1)-static[r['key']])))
            positives.append((r['group'],r['roles'],len(severe),int(severe.sum()),int(sum(stall))))
            risks.append((r['group'],[np.mean(severe),np.mean(stall)]))
            assert np.isclose(r['severe_frequency'],np.mean(severe)) and np.isclose(r['stall_frequency'],np.mean(stall))
            # Sampling uncertainty proxy assumes exchangeable independent banks within one profile.
            values.append((r['group'],[*(x.var(1,ddof=1)/r['banks']).ravel(),
                                        *abs(x[:,0]-x[:,1]).ravel()]))
        a=mean_group(values)
        out[name]=dict(profiles=len(primary),groups=len(set(r['group'] for r in primary)),
                       distinct_seeds=len({s for r in primary for s in r['seeds']}),
                       paired_banks=sum(x[2] for x in positives),
                       bank_positives=[sum(x[j] for x in positives) for j in [3,4]],
                       stopping_positives=[[sum(x[j] for x in positives if x[1][i]=='stop')
                                            for j in [3,4]] for i in range(3)],
                       static_mae_by_load=mean_group(ref),
                       group_weighted_prevalence=mean_group(risks),
                       rms_bank_mean_se=np.sqrt(a[:4]).tolist(),first_two_mean_absolute_gap=a[4:],
                       fold_fitting_counts=[sum(r['roles'][i]=='fit' and r['real']==real for r in rows) for i in range(3)])
    assert len(paths)==1101 and len({r['group'] for r in rows})==209
    out['timing']={}
    prior=ROOT/'colab-v2/r4p5/returned'
    for key in ('BN','BC','BG'):
        def times(fits):
            sec=[v for fit in fits for v in json.loads((prior/(key+fit)/'history.json').read_bytes())['seconds']]
            return np.percentile(sec,[50,90]).tolist()
        dev=times(['1-71','2-71','3-71'])
        refit=times(['0-71','0-173'])
        out['timing'][key]=dict(dev=dev,refit=refit)
    out['runtime_hours']={n:((np.sum([np.array(x['dev'])*3+np.array(x['refit'])*2
                      for x in out['timing'].values()],0)*n)/3600).tolist() for n in (40,64,80)}
    out['planning_only_required_standardized_gain']={}
    for count in (15,16,58):
        threshold=t.ppf(.975,count-1)
        out['planning_only_required_standardized_gain'][count]=brentq(
            lambda d:nct.sf(threshold,count-1,d*np.sqrt(count))-.8,0,3)
    return out


if __name__=='__main__':
    result=audit()
    report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(report)
