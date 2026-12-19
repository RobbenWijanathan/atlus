import xml.etree.ElementTree as ET
import pytest
import numpy as np
from atlus.simulation.phase6_replay import lengths,remap,classify
from atlus.simulation.phase6_split import split,targets
from atlus.simulation.phase6_audit import turn_codes
from types import SimpleNamespace as NS


@pytest.mark.parametrize('bend',[False,True])
def test_join_lengths_and_normalized_positions(bend):
    tail='100,100' if bend else '200,0'
    start='100,5' if bend else '105,0'
    net=ET.fromstring(f"""<net>
    <edge id="a" from="0" to="1"><lane id="a_0" length="100" shape="0,0 95,0"/></edge>
    <edge id="b" from="1" to="2"><lane id="b_0" length="100" shape="{start} {tail}"/></edge>
    <edge id=":x"><lane id=":x_0" length="4"/></edge>
    <edge id=":y"><lane id=":y_0" length="6"/></edge>
    <connection from="a" to="b" via=":x_0"/>
    <connection from=":x" to="b" via=":y_0"/>
    <connection from=":y" to="b"/>
    </net>""")
    old,new,turns,floor=lengths(net)
    assert floor==0 and turns['a','b']==10 and sum(new.values())==190
    vehicles=ET.fromstring("""<d><vehicle id="0" speedFactor="1" depart="0" departPos="20" arrivalPos="80">
        <route edges="a b"/></vehicle></d>""")
    rows=[dict(id='0',distance='140',status='arrived',scheduled='0',speed_factor='1',
               walk_start='0',walk_end='0')]
    expected=remap(vehicles,rows,old,new,turns)
    assert expected['0']==162
    assert float(vehicles[0].get('departPos'))==19
    assert float(vehicles[0].get('arrivalPos'))==76


def test_short_road():
    net=ET.fromstring('<net><edge from="0" id="a"><lane length="1" shape="0,0 .02,0"/></edge></net>')
    _,new,_,n=lengths(net)
    assert n==1 and new['a']==.1
    net[0][0].set('length','.07')
    with pytest.raises(ValueError):
        lengths(net)
    net[0][0].set('length','1')
    net[0][0].set('shape','0,0 0,0')
    with pytest.raises(ValueError):
        lengths(net)


def test_parallel_turn():
    g=NS(arcs=[NS(u=0,v=1,road=0),NS(u=1,v=0,road=0),NS(u=1,v=0,road=1),NS(u=1,v=2,road=2)])
    np.testing.assert_array_equal(turn_codes(g,np.array([0,0,0]),np.arange(1,4)),[2,1,0])


def test_clearance():
    assert classify(5,2,5,0)=='standstill'
    assert classify(5,2,5,1)=='partial'
    assert classify(0,0,0,5)=='cleared_late'
    assert classify(0,0,0,0)=='clear'
    assert classify(0,2,0,0)=='uninserted_only'
    assert classify(5,0,2,0)=='unresolved'


def test_repeats():
    def case(seed,n,c):
        return dict(load=n,seed=seed,points=35,completion=c,state='clear',digest=str(seed))
    lo=[case(1,125,100),case(2,125,100)]
    hi=[case(2,2000,80),case(1,2000,100)]
    row=targets(dict(profile=True),[lo,hi])
    assert row['severe'] and row['disagreement'] and row['severe_frequency']==.5
    assert row['y'][1][1]==.9
    with pytest.raises(ValueError):
        targets(dict(profile=True),[lo,hi[:1]])
    with pytest.raises(ValueError):
        targets(dict(profile=True),[lo,[hi[0],hi[0]]])


def test_split_reproducible():
    rows=[dict(group=f'{real}-{i}',profile=True,real=real,severe=i<9,standstill=i<4,
               family='f',roles=[None]*3) for real in (False,True) for i in range(32) for _ in range(2)]
    a=split(rows)
    first=[r['roles'][:] for r in rows]
    assert a==split(rows[::-1]) and first==[r['roles'] for r in rows]
    assert all(f['assess']['severe']==3 and f['stop']['severe'] for f in a['synthetic'])
    assert all(x['roles']==y['roles'] for x,y in zip(rows[::2],rows[1::2]))



def test_missing_group_cannot_enter_release():
    from atlus.simulation.phase6_publish import assemble
    from unittest.mock import patch
    with patch('atlus.simulation.phase6_quarantine.owners',return_value={'k':'base'}):
        with pytest.raises(ValueError,match='Partial'):
            assemble({'k':{}},{},{'high':{}},{},{})
        with pytest.raises(ValueError,match='Partial'):
            assemble({'k':{}},{},{'high':{}},{},{'outside':{}},{'base':{}})


def test_replay_cannot_exclude_unknown_failure():
    from atlus.simulation.phase6_quarantine import reproduce
    with pytest.raises(ValueError,match='Unexpected failure'):
        reproduce({}, {'h':{'error':'missing archive'}})


def test_grouped_distance_report():
    from atlus.simulation.phase6_results import contrast
    result=contrast([[2,1],[3,2],[4,3]])
    assert result['shift']==-1 and result['interval']==[-1,-1]
