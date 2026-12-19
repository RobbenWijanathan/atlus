"""Contracts before any trained Phase 4 run."""
from collections import Counter
import csv
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import pytest
from atlus.simulation.r4_phase4 import BUNDLE,LOCK,REPORT,PREFIX,allocation,sha
from atlus.simulation.r4_phase4_probe import SEEDS,N,static
from atlus.simulation.r4_phase4_contrasts import summarize
from atlus.simulation.r4_layouts import Design,build
from atlus.simulation.r4_demand import Domain,sample


def source():
    with Path(__file__).with_name("training_strata.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_phase4_archive_matches_design():
    if not BUNDLE.exists():
        pytest.skip("Requires the original Phase 3F archive")
    assert sha(BUNDLE) == LOCK
    design = source()
    with zipfile.ZipFile(BUNDLE) as z:
        rows = csv.DictReader(io.StringIO(z.read("train/pairs.csv").decode()))
        projected = dict.fromkeys(tuple(r[k] for k in design[0]) for r in rows)
    assert list(projected) == [tuple(r.values()) for r in design]


def test_phase4_fold_lock_and_blinding():
    rows = source()
    by_id = {x['base']:x for x in rows}
    assignments = allocation(rows)
    assert assignments==allocation([dict(x,delta='unknown',se='') for x in rows[::-1]])
    with (REPORT/(PREFIX+'folds.csv')).open() as f:
        assert list(csv.DictReader(f))==[dict(x,fold=str(x['fold'])) for x in assignments]
    assert Counter(r['base'] for r in assignments if r['role']=='assess')==Counter(list(by_id))
    for fold in (1,2,3):
        panel = [r for r in assignments if r['fold']==fold]
        assert len(set(x['base'] for x in panel))==len(panel)==178
        for role,n in [('fit',5),('stop',1),('assess',3)]:
            stress = [by_id[x['base']] for x in panel if x['role']==role and by_id[x['base']]['phase']=='3f']
            for col in ('family','edit'):
                assert sorted(Counter(r[col] for r in stress).values())==[n]*3
    with pytest.raises(ValueError):
        allocation(rows+[dict(rows[0],split='validation')])
    with pytest.raises(ValueError):
        allocation(rows+[dict(rows[0],base='other')])


def test_phase4_schedule():
    d = json.loads((REPORT/(PREFIX+'design.json')).read_bytes())
    assert d['bundle_sha256']==LOCK
    assert d['probes']['seeds']==list(SEEDS) and d['probes']['n_per_seed']==N
    assert d['primary']['loads']==[125,2000]
    assert set(SEEDS).isdisjoint(range(1200000,1200072))
    a = json.loads((REPORT/(PREFIX+'audit.json')).read_bytes())
    assert a['support']['common']['bases']==178
    assert a['support']['load_4000']['bases']==27
    assert a['common']==[['PFA','inbound','125'],['PFA','inbound','2000']]
    assert a['unreachable_inputs']==0


def test_phase4_static_geometry_and_weighting():
    offers = sample(Domain.square(2.5),'inbound',SEEDS[0],64)
    g = build(Design('grid',7,2.5))
    mask = [True]*len(g.movements)
    u,d,v = static(g,mask,offers)
    assert v>0 and np.all((0<=u)&(u<=100))
    assert np.all(u[d<=0]==0)
    u2,d2,v2 = static(g,mask,offers)
    np.testing.assert_array_equal(u,u2)
    np.testing.assert_array_equal(d,d2)
    assert v==v2
    result = summarize([[3,1,5,4],[2,3,8,7]],'x',125)
    assert result['gain']==.5 and result['wins']==result['losses']==1


def test_phase4_pair_bounds():
    rng = np.random.default_rng(92)
    u,v = rng.uniform(size=(2,100,20))
    a,b = u.mean(1),v.mean(1)
    gross = abs(u-v).mean(1)
    assert np.all(gross>=abs(a-b)-1e-12)
    assert np.all(gross<=np.minimum(a+b,2-a-b)+1e-12)
    np.testing.assert_allclose((gross+b-a)/2,np.maximum(v-u,0).mean(1))
    np.testing.assert_allclose((gross-b+a)/2,np.maximum(u-v,0).mean(1))
