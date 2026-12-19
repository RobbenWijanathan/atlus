import numpy as np
import pytest

from atlus.simulation.geometry import BANDS, Network, evaluate, integrated, norm, propose, score


def road(a,b):
    return (tuple(a),tuple(b),np.array([a,b]),True)


def distance(links, trips):
    net = Network(links)
    edges,pos,_,_ = net.snap(np.array(trips,dtype=float))
    return net.routes(edges,pos)


def test_one_way_and_disconnected():
    a,b,c,d = (0,0),(2000,0),(2000,2000),(0,2000)
    ring = [road(a,b),road(b,c),road(c,d),road(d,a)]
    trips = [[(100,0),(1900,0)],[(1900,0),(100,0)],[b,a]]
    np.testing.assert_allclose(distance(ring,trips),[1800,6200,6000])
    np.testing.assert_allclose(distance(ring+[road(b,a)],trips),[1800,1800,2000])
    assert np.isinf(distance([road(a,b),road(c,d)],[[a,d]])[0])


def test_grid_spokes_bridge_and_invariance():
    corners = [(0,0),(2000,0),(2000,2000),(0,2000)]
    pairs = list(zip(corners,corners[1:]+corners[:1]))
    grid = [road(x,y) for a,b in pairs for x,y in [(a,b),(b,a)]]
    trip = np.array([[corners[0],corners[2]]])
    assert distance(grid,trip)[0] == pytest.approx(4000)
    spokes = [road(x,y) for c in corners for x,y in [(c,(1000,1000)),((1000,1000),c)]]
    assert distance(spokes,trip)[0] == pytest.approx(np.sqrt(8)*1000)
    shift = np.array([500,700])
    rotated = [(str(v),str(w),np.vstack([p[0],p])[:,::-1]+shift,ok)
               for v,w,p,ok in reversed(grid)]
    assert distance(rotated,trip[:,:,::-1]+shift)[0] == pytest.approx(4000)
    other = [(tuple(p[0]+[4000,0]),tuple(p[1]+[4000,0]),p+[4000,0],ok)
             for _,_,p,ok in grid]
    trips = [[(0,0),(6000,0)],[(6000,0),(0,0)]]
    assert np.isinf(distance(grid+other,trips)).all()
    np.testing.assert_allclose(distance(grid+other+[road((2000,0),(4000,0))],trips),[6000,np.inf])


def test_split_at_shape_point_and_partial_access():
    a,b,c = (0,0),(1000,0),(2000,0)
    trips = [[(200,0),(1800,0)],[(1800,0),(200,0)]]
    for links in [[road(a,c)],[road(a,b),road(b,c)]]:
        np.testing.assert_allclose(distance(links,trips),[1600,np.inf])
    xy = np.array(trips+[[a,(0,2000)]])
    stats, ledger = evaluate(Network([road(a,c)]),'local',xy)
    assert stats['area_d']==pytest.approx(1/3)
    assert stats['accepted']==2 and stats['unreachable']==1
    assert stats['no_access']==1 and stats['disconnected']==1
    assert stats['road_d'] is None
    assert ledger['eligible'].tolist()==[True,True,False]


def test_ineligible_link_carries_through_traffic_without_direct_access():
    a,b,c,d = (0,0),(1000,0),(3000,0),(4000,0)
    links = [road(a,b),(*road(b,c)[:3],False),road(c,d)]
    np.testing.assert_allclose(distance(links,[[a,d],[a,(2000,0)]]),[4000,np.inf])


@pytest.mark.parametrize('work',BANDS)
def test_proposal_strata(work):
    xy = propose(work,1000)
    np.testing.assert_array_equal(xy,propose(work,1000))
    assert not np.array_equal(xy,propose(work,1000,102))
    lo,hi = BANDS[work]
    d = norm(xy[:,0]-xy[:,1])
    assert ((d>=lo)&(d<hi)).all()
    assert np.ptp(np.bincount(((d-lo)//500).astype(int)))<=1
    if work=='inbound':
        assert (norm(xy[:,1])<=1000).all()


def test_unserved_and_missing_cells():
    assert score([6]*4,[6,12,24,np.inf]) == pytest.approx(100*5/12)
    assert integrated([[90,80,50,10]]*4) == pytest.approx(60)
    for x in ([1],[-2,0],[1,np.nan]):
        with pytest.raises(ValueError):
            score([1,1],x)
    with pytest.raises(ValueError):
        integrated([[10]*4]*3)


def test_nested_volume_and_group_assignment():
    from atlus.simulation.layer_a import sample
    from atlus.simulation.assess_geometry import groups

    xy = propose('distributed',1200)
    d = norm(xy[:,0]-xy[:,1])
    full = sample(d,d>0,'distributed',1000,101)
    assert len(set(full))==1000
    assert sample(d,d>0,'distributed',250,101)==full[:250]
    with pytest.raises(ValueError):
        sample(d,d>0,'distributed',2000,101)
    rows = [dict(city_id=str(i),lat=0,lon=x,split_group=s) for i,(x,s) in
            enumerate([(0,'a'),(.1,'b'),(.2,'c'),(12,'c'),(30,'d')])]
    assert groups(rows)=={'0':'0','1':'0','2':'0','3':'0','4':'4'}


def test_shortest_route_reconstruction():
    from atlus.simulation.layer_a import route

    a,b,c = (0,0),(1000,0),(1000,1000)
    net = Network([road(a,b),road(b,c)])
    edges,offset,_,_ = net.snap(np.array([[[300,0],[1000,800]]]))
    adj = [[(1,1000,'first')],[(2,1000,'last')],[]]
    access = {(i,int(net.allowed[i,1])):('first' if i==edges[0,0] else 'last') for i in range(2)}
    assert route(net,adj,access,edges[0],offset[0],1500)==(['first','last'],300,800)


def test_directed_positions_against_explicitly_subdivided_grid():
    import networkx as nx

    rng = np.random.default_rng(117)
    links = []
    reference = nx.DiGraph()
    for x in range(4):
        for y in range(4):
            a = (x*1000,y*1000)
            for step in [(1000,0),(0,1000)]:
                b = (a[0]+step[0],a[1]+step[1])
                if max(b)>3000:
                    continue
                mode = rng.integers(3)
                for i,(start,end) in enumerate(((a,b),(b,a))):
                    if i==mode:
                        continue
                    links.append(road(start,end))
                    parts = [tuple(p) for p in np.linspace(start,end,5)]
                    reference.add_weighted_edges_from((u,v,250) for u,v in zip(parts,parts[1:]))
    coords = np.array(list(reference))
    trips = coords[rng.integers(len(coords),size=(200,2))]
    expected = dict(nx.all_pairs_dijkstra_path_length(reference))
    answer = [expected[tuple(a)].get(tuple(b),np.inf) for a,b in trips]
    np.testing.assert_allclose(distance(links,trips),answer)
    np.testing.assert_allclose(distance(links[::-1],trips),answer)


def test_audit_disallows_incomplete_accounting(tmp_path):
    from atlus.simulation.assess_layer_a import verify_cell

    (tmp_path/'requests.csv').write_text(
        'id,scheduled,distance,edge_from,edge_to,from_m,to_m,status,elapsed\n'
        '7,15,4000,0,1,12,43,arrived,6\n'
        '9,16,4000,2,3,48,33,no_path,inf\n')
    (tmp_path/'trips.xml').write_text('<out><tripinfo id="7" arrival="375"/></out>')
    row = dict(requested=2,no_path=1,arrived=1,collisions=0,teleports=0,status='complete',points=50)
    _,_,utility = verify_cell(tmp_path,row)
    assert utility=={'7':1.0,'9':0.0}
    with pytest.raises(ValueError):
        verify_cell(tmp_path,dict(row,points=100))
    with pytest.raises(ValueError):
        verify_cell(tmp_path,dict(row,requested=3))
