from dataclasses import replace
import os

import numpy as np
import pytest

from atlus.simulation import ann_v2_data as data
from atlus.simulation.graph_v2 import Drawing, Link, compile_graph
from atlus.simulation.net_v2 import convert
from atlus.simulation.policy_v2 import realize


def drawing():
    center = (0,0)
    arms = [(5000,0),(-5000,0),(0,5000),(0,-5000)]
    return compile_graph(Drawing(tuple(
        Link(str(a),str(b),(a,b)) for end in arms for a,b in
        [(end,center),(center,end)])))


@pytest.mark.skipif(not os.environ.get('SUMO_HOME'),reason='SUMO required')
def test_graph_batch_uses_legal_static_paths(tmp_path):
    g = drawing()
    cache = data.ProbeCache(g,'distributed')
    p = realize(g,'SFR')
    convert(g,p,tmp_path)
    net = tmp_path/'base.net.xml'
    x = data.pack(g,p,'distributed',1000,net,cache=cache)
    y = data.pack(g,p,'distributed',4000,net,cache=cache)
    assert len(cache._ledgers)==1
    assert len(x.route)==4096 and np.array_equal(x.paths,y.paths)
    assert np.array_equal(x.road[:,-1]*4,y.road[:,-1])
    assert len(x.conflicts)>0
    assert set(map(tuple,x.movement))=={m for m,ok in zip(g.movements,p.movement_mask) if ok}
    assert x.turn[:,data.TURN.index('green_share')].max()>0
    assert np.allclose(x.route[:,data.ROUTE.index('free_s')],x.route[:,1]*3.6/40)
    b = data.collate([x,y])
    assert np.all(b.paths[len(x.paths):]==y.paths+len(x.road))
    assert np.all(b.turns[len(x.turns):]==y.turns+len(x.turn))
    assert np.all(b.conflicts[len(x.conflicts):,:2]>=len(x.turn))
    bad = b.paths.copy()
    bad[-1] = 0
    with pytest.raises(ValueError,match='Foreign'):
        data.validate(replace(b,paths=bad))
    with pytest.raises(ValueError,match='Foreign'):
        cache.get(g,p,'local')
    # Independently compare all conflict and yielding bits to SUMO's reader.
    import sumolib
    reader = sumolib.net.readNet(str(net))
    look = {tuple(pair):i for i,pair in enumerate(x.movement)}
    expected = set()
    for node in reader.getNodes():
        items = []
        for e in node.getIncoming():
            for conn in e.getLane(0).getOutgoing():
                pair = (int(e.getID()[1:]),int(conn.getTo().getID()[1:]))
                items.append((look[pair],conn))
        for i,c in items:
            for j,d in items:
                if node.areFoes(node.getLinkIndex(c),node.getLinkIndex(d)):
                    expected.add((i,j,int(node.forbids(d,c))))
    assert set(map(tuple,x.conflicts))==expected


def test_unreachable_routes_retain_weight():
    from atlus.simulation.routing_v2 import Bank, Position, Trip, RouteLedger
    g = drawing()
    t = Trip(Position(0,1),Position(1,3),4000,0)
    bank = Bank(g.digest,(t,t))
    ledger = RouteLedger(g.digest,(None,None))
    paths,ptr,turns,mptr,route = data._paths(g,bank,ledger,{},(),1000)
    assert len(paths)==len(turns)==0
    assert not np.any(ptr) and not np.any(mptr)
    assert np.all(route[:,2]==1) and route[:,-1].sum()==1000
