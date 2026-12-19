from itertools import product
import os
from pathlib import Path
import zipfile

import numpy as np
import pytest
import shapely as sh

from atlus.simulation.r4_demand import BANDS, DENSITIES, Domain, count, sample, snap
from atlus.simulation.r4_score import integrate, summarize, utility, horizon, collect
from atlus.simulation.r4_simulation import simulate
from atlus.simulation.r4_panel import plan
from atlus.simulation.r4_layouts import Design, build, POLICIES
from atlus.simulation.graph_v2 import Drawing, Link, compile_graph


@pytest.mark.parametrize('workload',BANDS)
def test_streams(workload):
    a = sample(Domain.square(2.5),workload,77,125)
    b = sample(Domain.square(40),workload,77,2023)
    assert np.array_equal(a.scheduled,b.scheduled[:125])
    assert np.array_equal(a.speeds,b.speeds[:125])
    np.testing.assert_allclose(a.xy*16,b.xy[:125],rtol=0,atol=1e-8)
    lo,hi = BANDS[workload]
    assert (a.metres*4>=lo).all() and (a.metres*4<hi).all()
    if workload=='inbound':
        assert (np.linalg.norm(a.xy[:,1],axis=1)<=250).all()
    assert np.ptp(np.bincount(a.strata))<=1
    assert horizon(b)>max(b.scheduled+.45*b.metres)
    assert horizon(b)>7200


def test_mask_and_unsupported():
    poly = sh.box(-3000,-2000,3000,2000)-sh.box(-500,-500,500,500)
    d = Domain(poly,None)
    assert d.km2==23
    req = sample(d,'local',5,80)
    assert sh.contains_xy(poly,*req.xy.reshape(-1,2).T).all()
    with pytest.raises(ValueError,match='anchor'):
        sample(d,'inbound',100,2)
    with pytest.raises(ValueError,match='geometric support'):
        sample(Domain.square(.1),'cross',5,2,absolute=True,limit=1024)
    with pytest.raises(ValueError,match='coverage'):
        simulate(None,d,'local',1,'PFA',Path('.'),density=20)
    with pytest.raises(ValueError):
        Domain.square(-1)
    assert count(100,20,28)==2000
    assert abs(np.mean([count(.025,10,i) for i in range(2000)])-.25)<.04


def test_snap_radius_and_ties():
    g = build(Design('grid',5,10))
    xy = np.array([[[1187.5,1187.5],[0,0]]])
    a,_,dist = snap(g,xy,500)
    assert a[0,0]==-1 and dist[0,1]==0
    assert snap(g,xy+50000,500)[0].max()==-1
    assert a[0,1]==snap(g,xy,500)[0][0,1]
    g = compile_graph(Drawing((Link('a','b',((0,0),(1,0)),False),)))
    assert snap(g,xy,500)[0].max()==-1


def test_score_and_denominator():
    rows = [dict(status='arrived',distance=1000,scheduled=100,depart=130,arrival=208,
                 walk_start=50,walk_end=50)]
    rows += [dict(status=status,distance=1000,arrival=-1) for status in
             ('unsnappable','no_path','unfinished','not_inserted','coincident')]
    s = summarize(rows)
    assert rows[0]['seconds']==180
    assert s['points']==pytest.approx(100*2/3/6)
    assert s['backlog_4200']==2
    assert s['utilities']['3']==50
    assert utility(1000,360)==0 and utility(1000,50)==100
    assert summarize([])['points'] is None
    with pytest.raises(ValueError):
        utility(0,1)
    with pytest.raises(ValueError):
        summarize([dict(status='pending')])


def test_invalid_simulation(tmp_path):
    stats = '<statistics><teleports total="{}"/><safety collisions="0"/><performance end="5200"/></statistics>'
    rows = [dict(id=0,status='pending',scheduled=0)]
    (tmp_path/'stats.xml').write_text(stats.format(1))
    with pytest.raises(ValueError,match='Invalid simulation'):
        collect(rows,tmp_path,5200)
    (tmp_path/'stats.xml').write_text(stats.format(0))
    (tmp_path/'trips.xml').write_text('<tripinfos/>')
    with pytest.raises(ValueError,match='Missing'):
        collect(rows,tmp_path,5200)
    (tmp_path/'trips.xml').write_text('<tripinfos>'+2*'<tripinfo id="0" depart="0" arrival="3"/>'+'</tripinfos>')
    with pytest.raises(ValueError,match='duplicate'):
        collect(rows,tmp_path,5200)


def test_panel():
    records = plan()
    assert len(records)==6912 and sum(r['pilot'] for r in records)==36
    rows = [dict(density=d,workload=w,policy=p,seed=s,coverage_status='closed',mode='density',
                 protocol='v',graph='g',domain='m',radius=500,absolute=False,
                 offered=s,utilities={'4':s*(60 if d==20 else 0)})
            for d,w,p,s in product(DENSITIES,BANDS,POLICIES,[1,2])]
    assert integrate(rows,[1,2])['estimate']==20
    for invalid in [rows[1:],rows+rows[:1],[dict(rows[0],graph='z')]+rows[1:]]:
        with pytest.raises(ValueError):
            integrate(invalid,[1,2])


@pytest.mark.skipif('SUMO_HOME' not in os.environ,reason='SUMO required')
def test_simulation_and_resume(tmp_path):
    d = Domain.square(2.5)
    g = build(Design('grid',5,2.5))
    def simulate_case():
        return simulate(g,d,'local',91,'SFA',tmp_path,fixed=100)
    r = simulate_case()
    assert r['simulated'] and sum(r['counts'].values())==100
    assert r==simulate_case()
    assert len(list(tmp_path.glob('*.zip')))==1
    empty = simulate(None,d,'local',91,'PFA',tmp_path,fixed=100)
    assert empty['points']==0 and empty['counts']=={'unsnappable':100}
    assert simulate(None,d,'local',91,'PFA',tmp_path,fixed=0)['points'] is None
    with zipfile.ZipFile(tmp_path/(r['key']+'.zip'),'a') as z:
        with pytest.warns(UserWarning):
            z.writestr('ledger.csv',b'invalid')
    with pytest.raises(ValueError,match='archive'):
        simulate_case()
