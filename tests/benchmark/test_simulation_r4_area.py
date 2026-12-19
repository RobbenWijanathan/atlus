from itertools import product

import numpy as np
import pytest
import shapely as sh

from atlus.simulation.r4_drawing import compile_area
from atlus.simulation.r4_layouts import Design, generate, POLICIES
from atlus.simulation.r4_pair import compare
from atlus.simulation.r4_demand import DENSITIES, BANDS, sample
from atlus.simulation.scale_layouts import resize
from atlus.simulation.graph_v2 import Drawing, Link


def test_canonical_and_units():
    d = generate(Design('grid',5,5))
    def area(s,units,canonical):
        h = s*2500
        return compile_area(resize(d,s),sh.box(-h,-h,h,h),(0,0),
                            coverage='closed',units=units,canonical=canonical)
    g,m,_ = area(1,'m',False)
    g2,m2,_ = area(.001,'km',False)
    assert g.digest==g2.digest and m.km2==m2.km2==25
    g3,m3,_ = area(2,'m',False)
    g4,m4,_ = area(1,'m',True)
    assert g3.digest==g4.digest!=g.digest
    assert m3.km2==m4.km2==100
    with pytest.raises(ValueError):
        area(1,'pixels',False)


def test_geographic_routing_exterior():
    # Routing links need not terminate within the service polygon.
    d = Drawing((Link('a','b',((19.98,40.),(20.02,40.))),))
    graph,area,audit = compile_area(d,sh.box(19.99,39.99,20.01,40.01),(20.,40.),units='WGS84')
    assert audit['max_relative_error']<.01 and 3.7<area.km2<3.9
    assert 3300<graph.roads[0].length<3500 and area.coverage=='unknown'
    assert max(x for x,y in graph.nodes)>area.polygon.bounds[2]


def test_multipart_and_anchor():
    d = Drawing(())
    poly = sh.MultiPolygon([sh.box(0,0,400,400),sh.box(1000,0,1600,400)])
    graph,domain,_ = compile_area(d,poly,(200,200),coverage='closed')
    assert graph is None and domain.km2==.4
    with pytest.raises(ValueError,match='support'):
        sample(domain,'inbound',27,45,limit=40960)
    # Use an anchor in a larger component so each separation stratum has support.
    poly = sh.MultiPolygon([sh.box(0,0,900,400),sh.box(1000,0,1600,400)])
    _,domain,_ = compile_area(d,poly,(120,200),coverage='closed')
    xy = sample(domain,'inbound',27,45).xy
    assert np.max(np.linalg.norm(xy[:,1]-domain.anchor,axis=1))<=domain.diameter/np.sqrt(200)


def test_pair_rejects_exposure_changes_and_keeps_banks():
    seeds = range(8)
    before = [dict(seed=s,policy=p,workload=w,density=d,offered=n,driver=s,mode='density',
                   domain='canvas',protocol='x',graph='a',radius=500,absolute=False,backlog_4200=0,
                   coverage_status='closed',horizon=4201,utilities={str(c):45*n for c in (3,4,5)})
              for s,p,w,d in product(seeds,POLICIES,BANDS,DENSITIES) for n in [d+s]]
    after = [dict(r,graph='b',utilities={str(c):50*r['offered'] for c in (3,4,5)}) for r in before]
    result = compare(before,after,seeds)
    assert result['delta']==5 and result['exploratory_interval']==[5,5]
    after[0]['offered'] += 1
    with pytest.raises(ValueError,match='exposure'):
        compare(before,after,seeds)
