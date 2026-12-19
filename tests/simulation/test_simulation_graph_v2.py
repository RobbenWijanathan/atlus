import numpy as np
import pytest

from atlus.simulation.graph_v2 import Link, Drawing, Frame, compile_graph
from atlus.simulation.demand_v2 import requests, probes, Snapper
from atlus.simulation.routing_v2 import Bank, Position, Trip, assign


def link(a,b,*mid,**kwargs):
    return Link(str(a),str(b),(a,*mid,b),**kwargs)


def one(g,x,y,mask=None):
    bank = Bank(g.digest,(Trip(Position(*x),Position(*y),1,0),))
    return assign(g,mask if mask is not None else (True,)*len(g.movements),bank).routes[0]


def test_equivalent_input_and_frame():
    a,b,c,d = (0,0),(50,0),(100,0),(100,20)
    g = compile_graph(Drawing((link(a,c),link(c,a))))
    split = [link(a,b),link(b,c),link(c,b),link(b,a)]
    h = compile_graph(Drawing(tuple(reversed(split))))
    assert h.digest==g.digest and len(h.arcs)==2
    rotated = Drawing((Link('new','other',((5,7),(5,107))),
                       Link('other','new',((5,107),(5,57),(5,7)))))
    assert compile_graph(rotated,Frame((5,7),90)).digest==g.digest
    assert compile_graph(Drawing((link(a,c,d),))).digest!=g.digest
    assert compile_graph(Drawing((link(a,c),))).digest!=g.digest
    assert compile_graph(Drawing((link(a,c),link(c,a)),(('isolated',d),))).digest!=g.digest


def test_crossing_bridge_parallel_and_isolated():
    a,b,c,d = (-10,0),(10,0),(0,-10),(0,10)
    g = compile_graph(Drawing((link(a,b),link(c,d,level=1,access=False))))
    assert not g.movements and len(g.nodes)==4
    with pytest.raises(ValueError):
        one(g,(0,1),(1,1))
    h = compile_graph(Drawing((link(a,b),link(a,b,(0,1)),link(c,d))))
    assert len(h.roads)==3 and one(h,(0,2),(2,2)) is None
    assert len(set(x.points for x in h.roads))==3
    i,offset,xy = Snapper(g).snap(np.array([[[1,3],[3000,3000]]]))
    assert i.tolist()==[[0,-1]] and offset[0,0]==11 and np.isnan(xy[0,1]).all()


def test_reject_malformed():
    for points in (((0,0),(0,0)),((0,0),(np.inf,1)),((0,0),(0.00001,0))):
        with pytest.raises(ValueError):
            compile_graph(Drawing((Link('a','b',points),)))
    with pytest.raises(ValueError,match='coincident'):
        compile_graph(Drawing((Link('a','b',((0,0),(1,0))),Link('x','y',((1,0),(2,0))))))
    with pytest.raises(ValueError,match='Inconsistent'):
        compile_graph(Drawing((Link('a','b',((0,0),(1,0))),Link('b','c',((2,0),(3,0))))))
    with pytest.raises(ValueError):
        compile_graph(Drawing((link((0,0),(10,0)),)),Frame(half_m=0))


def test_behind_on_one_way_and_node_endpoint():
    a,b,c,d = (0,0),(100,0),(100,100),(0,100)
    g = compile_graph(Drawing((link(a,b),)))
    assert one(g,(0,70),(0,20)) is None
    assert one(g,(0,20),(0,70)).metres==50
    ring = compile_graph(Drawing((link(a,b),link(b,c),link(c,d),link(d,a))))
    i = next(i for i,r in enumerate(ring.roads) if r.points==(a,b))
    route = one(ring,(i,70),(i,20))
    assert route.metres==350 and route.arcs[0]==route.arcs[-1]
    assert len(route.arcs)==5
    assert one(ring,(i,100),(i,0)).metres==300
    assert one(ring,(i,20),(i,70)).metres==50


def test_structural_ban_and_turn_detour():
    a,b,c,d = (0,0),(100,0),(200,0),(100,100)
    links = (link(a,b),link(b,c),link(b,d),link(d,b))
    g = compile_graph(Drawing(links,forbidden=((0,1),)))
    start,end = [next(i for i,r in enumerate(g.roads) if r.points==p)
                 for p in ((a,b),(b,c))]
    r = one(g,(start,80),(end,30))
    assert r.metres==250 and r.depart_m==80 and r.arrival_m==30
    assert all(t in g.movements for t in zip(r.arcs,r.arcs[1:]))
    assert one(g,(start,80),(end,30),(False,)*len(g.movements)) is None
    with pytest.raises(ValueError):
        assign(g,(),Bank(g.digest,()))
    with pytest.raises(ValueError):
        assign(g,(True,)*len(g.movements),Bank('foreign',()))


def test_exact_paths_against_independent_enumeration():
    a,b,c,d = (0,0),(100,0),(100,100),(0,100)
    links = tuple(link(x,y) for u,v in [(a,b),(b,c),(c,d),(d,a),(a,c)]
                  for x,y in [(u,v),(v,u)])
    g = compile_graph(Drawing(links))
    for mask in ((True,)*len(g.movements),tuple(i%3!=1 for i in range(len(g.movements)))):
        turns = {m for m,ok in zip(g.movements,mask) if ok}
        for i,road in enumerate(g.roads):
            for j,dest in enumerate(g.roads):
                x,y = road.length*.6,dest.length*.2
                route = one(g,(i,x),(j,y),mask)
                costs = []

                def visit(path):
                    first,last = path[0],path[-1]
                    if last in dest.arcs:
                        cost = sum(g.arcs[k].length for k in path[:-1])
                        cost += g.position(last,y)-g.position(first,x)
                        if cost>=0:
                            costs.append(cost)
                    if len(path)>1 and last in path[:-1]:
                        return
                    for k in g.outgoing[g.arcs[last].v]:
                        if (last,k) in turns and (k not in path or k==first):
                            visit(path+[k])

                for arc in road.arcs:
                    visit([arc])
                if costs:
                    assert route.metres==pytest.approx(min(costs))
                else:
                    assert route is None


def test_bank_prefix_and_probe_independence():
    lines = tuple(link((-5000,y),(5000,y)) for y in range(-5000,5001,500))
    graph = compile_graph(Drawing(lines))
    high = requests(graph,'inbound',72,4000)
    low = requests(graph,'inbound',72,1000)
    assert low.trips==high.trips[:1000]
    assert high!=requests(graph,'inbound',73,4000)
    for bank in (low,high,probes(graph,'inbound')):
        bins = np.bincount([int((t.direct-3000)//500) for t in bank.trips])
        assert len(bins)==6 and np.ptp(bins)<=1
        assert all(0<=t.depart<3600 for t in bank.trips)
    assert len(probes(graph,'inbound').trips)==4096


def test_reverse_start_and_destination_partial_lengths():
    a,b,c = (0,0),(100,0),(200,0)
    g = compile_graph(Drawing((link(c,b),link(b,a)),protected=(str(b),)))
    r = one(g,(1,40),(0,70))
    assert (r.depart_m,r.arrival_m,r.metres)==(60,30,70)
    assert one(g,(0,70),(1,40)) is None


def test_bank_support_failure_is_explicit():
    graph = compile_graph(Drawing((link((0,0),(100,0),access=False),)))
    with pytest.raises(ValueError,match='accessible'):
        requests(graph,'inbound',1,10)


def test_shortcuts_blocked_at_reversal_and_legal_return_preserved():
    from atlus.simulation.policy_v2 import realize
    a,b,c,d = (0,0),(100,0),(200,0),(200,100)
    links = (link(a,b),link(b,a),link(b,c),link(c,d),link(d,b))
    g = compile_graph(Drawing(links,protected=(str(c),str(d))))
    i = next(i for i,r in enumerate(g.roads) if r.points==(a,b))
    assert realize(g,'PFR').movement_mask.count(False)==1
    assert one(g,(i,10),(i,5),realize(g,'PFR').movement_mask).metres==5
