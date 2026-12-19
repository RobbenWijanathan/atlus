import xml.etree.ElementTree as ET
import numpy as np
import pytest
from atlus.simulation.phase5_directions import inspect
from atlus.simulation.phase5_extend import queue_cycles
from atlus.simulation.phase5_diagnosis import comparison, radii
from atlus.simulation.phase5_junctions import verify_lengths


def test_parallel_return_is_distinct():
    net = b"""<net><edge id="a" from="1" to="2" shape="0,0 1,0"/>
    <edge id="b" from="2" to="1" shape="1,0 0.5,1 0,0"/>
    <edge id="c" from="2" to="1" shape="1,0 0,0"/>
    <connection from="a" to="b" dir="l"/>
    <connection from="a" to="c" dir="t"/></net>"""
    rows = inspect(net,b"Ambiguity in turnarounds computation at junction '2'.")['discrepancies']
    assert len(rows)==1 and rows[0]['flagged'] and rows[0]['endpoint'] and not rows[0]['reverse']


def test_queue_heads():
    frame = ET.fromstring("""<t><v lane="a_0" pos="2" id="x" speed="0"/>
    <v lane="b_0" pos="2" id="y" speed="0"/></t>""")
    routes = {'x':['a','b'],'y':['b','a']}
    assert queue_cycles(frame,routes)==[['a_0','b_0']]
    frame[0].set('speed','3')
    assert not queue_cycles(frame,routes)


def test_length_reconciliation(tmp_path):
    net = ET.fromstring("""<net><lane id=":i_0" length="3"/><lane id=":j_0" length="7"/>
    <connection from="a" to="b" via=":i_0"/><connection from=":i" to="b" via=":j_0"/>
    <connection from=":j" to="b"/></net>""")
    (tmp_path/'drivers.xml').write_text('<x><vehicle id="0"><route edges="a b"/></vehicle></x>')
    trips = {'0':dict(arrival=1,routeLength=110)}
    assert verify_lengths(net,tmp_path,[dict(route_m=100)],trips)==(1,0)


def test_unit_is_group():
    out = comparison(dict(synthetic={'a':[[1],[1],[1]],'b':[[3]]},real={'c':[[5]]}))
    np.testing.assert_allclose(out['difference'],[3])


def test_incomplete_radius_set():
    with pytest.raises(ValueError):
        radii([dict(profile=1,load=125,baseline=100)])


def test_shadow_preserves_connector_checks():
    from atlus.simulation.phase5_shadow import review
    net = ET.fromstring("""<net><lane id=":via"/>
    <edge id="a" from="1" to="2"/><edge id="b" from="2" to="1"/>
    <connection from="a" to="b" via=":via" dir="r" state="m"/></net>""")
    log = b"Ambiguity in turnarounds computation at junction '2'."
    checks = dict(verified=True,reverse=0,returns=1,other=0)
    assert review(net,log,checks)
    assert not review(net,log,dict(checks,reverse=1))
    assert not review(net,log,dict(checks,verified=False))
    net.find('connection').set('via','missing')
    assert not review(net,log,checks)
