"""Checks independent of the acquisition scorer and training implementation."""
import os

import numpy as np
import pytest

from atlus.simulation.ann_v2_bundle import FIELDS, SHARED, POLICIES, inputs
from atlus.simulation.ann_v2_data import pack
from atlus.simulation.graph_v2 import Drawing, Frame, Link, compile_graph
from atlus.simulation.net_v2 import convert
from atlus.simulation.policy_v2 import realize
from atlus.simulation.snapshot_v2 import reconstruct


def test_reconstruction_uses_request_clock_and_full_denominator(tmp_path):
    # 1 km reference is 90 s. Scheduled-to-arrival 225 s gives half credit.
    (tmp_path/'requests.csv').write_text(
        'id,scheduled,distance,status\na,10,1000,pending\nb,20,1000,pending\n'
        'c,90,1000,pending\nd,20,1000,no_path\n')
    path = tmp_path/'trips.xml'
    path.write_text('<tripinfos><tripinfo id="a" depart="145" arrival="235"/>'
                    '<tripinfo id="b" depart="20" arrival="-1"/>'
                    '<tripinfo id="c" depart="-1" arrival="-1"/></tripinfos>')
    assert reconstruct(tmp_path,4)==dict(points=12.5,arrived=1,waiting=1,running=1,
                                         no_path=1,backlog=.5)
    path.write_text('<tripinfos/>')
    with pytest.raises(ValueError,match='missing trip'):
        reconstruct(tmp_path,4)


@pytest.mark.skipif(not os.environ.get('SUMO_HOME'), reason='netconvert required')
def test_end_to_end_static_features_ignore_metadata_and_outcomes(tmp_path):
    points = [(0,0),(4500,0),(-4200,0),(0,4750),(0,-4900)]
    arcs = [(i,j) for k in range(1,5) for i,j in [(0,k),(k,0)]]
    first = Drawing(tuple(Link(str(i),str(j),(points[i],points[j])) for i,j in arcs))
    frame = Frame((611000,912000),90)
    locations = [(611000-y,912000+x) for x,y in points]
    second = Drawing(tuple(Link('id'+str(40-i),'id'+str(40-j),(locations[i],locations[j]))
                           for i,j in reversed(arcs)))
    results = []
    for i,g in enumerate([compile_graph(first),compile_graph(second,frame)]):
        path = tmp_path/str(i)
        path.mkdir()
        policy = realize(g,'SFR')
        convert(g,policy,path)
        net = path/'base.net.xml'
        os.utime(net,(1700000000+i,1700000000+i))
        (path/'outcomes.csv').write_text('elapsed,points\n'+str(i*200)+','+str(100*i))
        (path/'run.json').write_text('{"city":"arbitrary'+str(i)+'","seconds":'+str(i)+'}')
        results.append(inputs(pack(g,policy,'distributed',4000,net)))
    assert results[0].keys()==results[1].keys()==set(SHARED+FIELDS)
    for key in results[0]:
        np.testing.assert_array_equal(results[0][key],results[1][key],err_msg=key)


def test_loader_keeps_outcomes_and_admin_data_out_of_predictors(tmp_path):
    pytest.importorskip('torch')
    from atlus.simulation.ann_v2_train import Dataset,partition,simple
    from atlus.simulation.ann_v2_bundle import expected
    from atlus.simulation.ann_v2_train import train
    import torch
    torch.set_num_threads(1)
    rows = [dict(city=str(i),group=str(i),fold=i+1) for i in range(3)]
    for i,row in enumerate(rows):
        folder = tmp_path/row['city']
        folder.mkdir()
        raw = dict(xy=np.zeros((2,2)),ends=np.array([[0,1]]),centerline=np.zeros((2,2)),
                   shape_ptr=np.array([0,2]))
        item = dict(road=np.ones((1,18),'f')*(i+1),turn=np.zeros((0,14),'f'),
                    movement=np.empty((0,2),int),conflicts=np.empty((0,3),int),
                    paths=np.array([0]),path_ptr=np.array([0,1]),turns=np.array([],int),
                    turn_ptr=np.array([0,0]),route=np.ones((1,9),'f'),context=np.ones((1,9),'f'))
        np.savez(folder/'x.npz',**raw,**{p+k:v for p in POLICIES for k,v in item.items()})
        y = np.full((8,4,2,2,2),np.nan)
        y[expected(0)] = [.2*i,0.]
        np.savez(folder/'y.npz',labels=y)
    groups,test = partition(rows,1)
    first = Dataset(tmp_path,rows)
    y[expected(0)] = [1.,1.]
    np.savez(tmp_path/'0'/'y.npz',labels=y)
    second = Dataset(tmp_path,[dict(r,seconds=1e6,order=70) for r in rows])
    assert not np.array_equal(first.labels,second.labels)
    for a,b in zip(first.data[0],second.data[0]):
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
    for kind in ('mean','ridge','directness','trees'):
        np.testing.assert_array_equal(simple(first,groups,test,kind),simple(second,groups,test,kind))
    # Poison held-out static features. Training statistics and fits must be invariant.
    second.data[0][0]['summary'] = np.full(134,1e7,dtype=np.float32)
    def weight_state(ds,name):
        dest = tmp_path/name
        dest.mkdir()
        job = dict(kind='dense',seed=71,fold=1,lr=.001)
        train(ds,groups,test,job,dest,'cpu',1)
        return torch.load(dest/'resume.pt',weights_only=True)['model']
    initial = weight_state(first,'initial')
    changed = weight_state(second,'changed')
    for name,value in initial.items():
        torch.testing.assert_close(value,changed[name],rtol=0,atol=0)


def test_audit_diagnostics_are_parent_balanced_and_omit_legacy_controls():
    from atlus.simulation.verify_ann_v2 import describe
    from atlus.simulation.ann_v2_bundle import LOADS
    def observations(group,base):
        for q in LOADS:
            for p in POLICIES:
                for b in ([1,2] if q==4000 else [1]):
                    yield dict(group=group,policy=p,load=q,engine=1,bank=b,
                               points=base+10*(p[0]=='S')+4*(b-1),backlog=.1,standstill=0,
                               no_path=0,waiting=0,exposed=40)
        yield dict(group=group,policy='LFA',load=4000,engine=1,bank=1,points=100,
                   backlog=0.,standstill=0,no_path=0,waiting=0,exposed=0)
    d = describe({'one':list(observations('a',10)),'two':list(observations('a',30)),
                  'three':list(observations('b',60))})
    assert d['groups']==2 and d['maps']==3
    np.testing.assert_allclose(d['curve'][-1],[47.,1.,0.,0.,.1,0.])
    np.testing.assert_allclose(d['high_contrasts'],[10.,0.,0.])
    assert d['mean_noise_variance']==4 and d['policy_variance']==25
    assert d['bank_gap']==4 and d['policy_range']==10
    assert d['signals_lower_both']==0
    np.testing.assert_allclose(np.array(d['signal_pair'])[:,0],[42.,52.])
