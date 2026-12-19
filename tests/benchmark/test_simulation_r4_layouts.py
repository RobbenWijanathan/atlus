from dataclasses import replace
import networkx as nx
import numpy as np
import pytest

from atlus.simulation.r4_layouts import Design, FAMILIES, build, measure, panel


@pytest.mark.parametrize('family',FAMILIES)
def test_metric_siblings(family):
    d = Design(family,10,5,redundancy=.7,one_way=.15,crossings=3)
    a,b = build(d),build(replace(d,km=20))
    assert a.digest == build(d).digest != b.digest
    assert len(a.nodes)==len(b.nodes)==100
    assert max(abs(x) for xy in a.nodes for x in xy)<=2500
    assert sum(len(r.arcs)==1 for r in a.roads)==round(.15*len(a.roads))
    np.testing.assert_allclose(sorted(r.length*4 for r in a.roads),
                               sorted(r.length for r in b.roads),rtol=0,atol=.008)
    assert nx.is_strongly_connected(nx.DiGraph((e.u,e.v) for e in a.arcs))


def test_cut_redundancy_and_direction():
    d = Design('grid',10,10)
    a = measure(d)
    b = measure(replace(d,crossings=1))
    c = measure(replace(d,redundancy=0,crossings=1))
    e = measure(replace(d,one_way=.2))
    assert a['bridges']==0 and b['bridges']==1
    assert a['cycles']-b['cycles']==9
    assert c['roads']==99 and c['bridges']==99
    assert e['arcs']==a['arcs']-36 and e['roads']==a['roads']
    assert a['policies']==8 and a['signals']>0


def test_limits_and_strata():
    assert len(set(panel()))==225
    assert measure(Design('radial',80,2.5))['status']=='short or self-crossing road'
    with pytest.raises(ValueError,match='Invalid crossing'):
        build(Design('organic',5,10,crossings=7))
    with pytest.raises(ValueError,match='redundant'):
        build(Design('grid',5,10,redundancy=0,crossings=1,one_way=.1))
    with pytest.raises(ValueError,match='Invalid design'):
        build(Design('organic',5,float('nan')))
    assert len(build(Design('grid',80,40)).nodes)==6400


def test_high_directionality_preserves_the_bridge():
    row = measure(Design('grid',10,20,crossings=1,one_way=.9))
    assert row['bridges']==1 and abs(row['one_way_share']-.9)<.005
