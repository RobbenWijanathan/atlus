import numpy as np
import pytest

pytest.importorskip('osmium')
from atlus.simulation.r4d_transfer import select, connected, Link, ROOT


def test_source_separation():
    records = [dict(city=k,sha256=h,path=k) for k,h in zip('abcdef','112345')]
    sources = {k:dict(role='confirmation' if k=='b' else 'development',quarantine_group=int(k=='c'),
                      r4_group='group' if k in 'de' else k,boundary='missing' if k=='f' else 'candidate',
                      west=0,east=1,south=0,north=1) for k in 'abcdef'}
    catalog = {k:dict(longitude=0,latitude=0) for k in 'abcdef'}
    assert [r['city'] for r in select(records,sources,catalog) if not r['exclude']]==['d']


def test_connectivity_selection_preserves_direction():
    links = [Link('a','b',((0.,0.),(100.,0.))),Link('b','a',((100.,0.),(0.,0.))),
             Link('b','c',((100.,0.),(200.,0.))),Link('b','d',((100.,0.),(3000.,0.)))]
    graph,info = connected(links,2.5)
    assert len(graph.arcs)==2
    assert info['retained']==pytest.approx(2/3)
    assert info['raw_nodes']==3


def test_city_weighting():
    pytest.importorskip('catboost')
    from atlus.simulation.r4d_score import summary
    def case(city,v):
        return dict(city=city,retained=1,actual=[[0,0],[0,0]],
                    predictions={k:[[v,v],[v,v]] for k in ('static','tree','full','V','G')})
    r = summary([case('a',1),case('a',3),case('b',8)])
    assert r['cities']==2 and r['windows']==3 and r['V']['service']==5


def test_report_keeps_network_changes():
    pytest.importorskip('catboost')
    from atlus.simulation.r4d_report import network_digest, categories
    body = b'<net version="1"><edge id="0"/></net>'
    assert network_digest(b'<!-- generated at time A -->'+body)==network_digest(body)
    assert network_digest(body)!=network_digest(body.replace(b'id="0"',b'id="1"'))
    assert categories(b'Warning: Found angle of 123\nWarning: Ambiguity in turnarounds')=={'angle','uturn'}


@pytest.mark.skipif(not (ROOT/'full-tree/manifest.json').exists(),reason='Requires saved local training artifacts')
def test_standalone_matches_original_fold():
    import torch
    from atlus.simulation.r4d_score import models, predict, Panel, RET
    torch.set_num_threads(2)
    p = Panel()
    networks,full = models(p)
    ids = p.split(1)[2]
    idx = ids[0]
    data = []
    for side in ('parent','child'):
        with np.load(p.root/'features'/(p.pairs[idx][side]+'.npz')) as z:
            data.append({k:z[k] for k in z.files if k not in ('codes','utility')})
    result = predict(data,networks[:1],full,p.change.shape[-1])
    for name,folder in (('V',RET/'V1-71'),('G',RET/'G1-71'),('tree',p.root/'T1')):
        with np.load(folder/'predictions.npz') as z:
            assert z['ids'][0]==idx
            np.testing.assert_allclose(result[name],z['y'][0][:,[0,2]]*100,atol=.005)
