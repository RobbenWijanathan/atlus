from atlus.simulation.experiment import passenger_links, evaluate, mph
from xml.etree import ElementTree as ET


def test_movement():
    net = ET.fromstring("""<net>
        <edge id="a"><lane index="0" allow="bus"/><lane index="1"/></edge>
        <edge id="b"><lane index="0"/></edge>
        <edge id="c"><lane index="0"/></edge>
        <connection from="a" to="b" fromLane="0" toLane="0"/>
        <connection from="a" to="b" fromLane="1" toLane="0"/>
        <connection from="b" to="c" fromLane="0" toLane="0"/>
        </net>""")
    links = passenger_links(net)
    assert len(links['a','b']) == 1
    assert ('a','c') not in links
    assert round(mph(20), 2) == 8.94


def test_probe_failures():
    assert evaluate({'a': ['x','y']}, {'a': ['x','y']}, 0)
    assert not evaluate({'a': ['x','y']}, {}, 0)
    assert not evaluate({'a': ['x','y']}, {'a': ['x','z']}, 0)
    assert not evaluate({'a': ['x','y']}, {'a': ['x','y']}, 1)
    assert not evaluate({}, {}, 0)
