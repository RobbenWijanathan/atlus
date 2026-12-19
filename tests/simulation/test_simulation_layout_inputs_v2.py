"""Matched timing, synthetic demand and SUMO load checks on isolated fixtures."""
from collections import Counter
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from atlus.simulation import layout_sumo_v2 as load
from atlus.simulation.demand_v2 import Snapper
from atlus.simulation.designs_v2 import generate, schedule, materialize
from atlus.simulation.graph_v2 import compile_graph
from atlus.simulation.layout_demand_v2 import matched, local_bank, fixed_area, EDITS
from atlus.simulation.net_v2 import phase_plan, install_programs, check_program
from atlus.simulation.signal_cycle_v2 import cycle_stats, stripped
from atlus.simulation.signal_measures_v2 import compute, mismatch


def test_clearance_and_no_geometry_change(tmp_path):
    links = {i:(f'e{i}',f'e{i+4}') for i in range(4)}
    net = ET.Element('net')
    ET.SubElement(net,'tlLogic',id='j',offset='0',type='static')
    for i,(a,b) in links.items():
        ET.SubElement(net,'connection',attrib={'from':a,'to':b,'tl':'j','linkIndex':str(i)})
    path = tmp_path/'net.xml'
    ET.ElementTree(net).write(path)
    start = stripped(path)
    for cycle,greens in [(90,[17,17,16,16]),(60,[9,9,9,9])]:
        install_programs(path,cycle)
        assert stripped(path)==start
        phases = phase_plan(links,cycle)
        assert [s for s,_ in phases[::3]]==greens
        check_program(ET.parse(path).find('tlLogic'),links,cycle)
        ids = {f'e{i}':'j' for i in range(4)}
        assert mismatch(path,ids,Counter(dict(zip(ids,greens))))==0
        assert mismatch(path,ids,Counter(e0=12))==pytest.approx(1-greens[0]/sum(greens))
        assert cycle_stats(path)['mean_green']==pytest.approx(sum(greens)/(cycle*4))
    with pytest.raises(ValueError,match='too short'):
        phase_plan({i:(f'e{i}','e10') for i in range(7)},60)


def test_inactive_controller_is_retained():
    rows = [dict(controllers=n,planned_crossings=n,arms={'2':n},
            **{k+t: (2 if n and t=='60' else 1) for k in
            ('service','backlog','network','approach','stopped') for t in ('60','90')})
            for n in (1,0)]
    summary = compute(rows)
    assert summary['no_ops']==1 and summary['service']['diff']==.5


def test_paired_trip_banks_include_raw_locations_and_unchanged_physical_positions():
    record,edits = generate(next(schedule()))
    graphs = [compile_graph(materialize(record,e)) for e in EDITS]
    snappers = [Snapper(g) for g in graphs]
    v = matched(snappers,3407,count=120)
    assert np.all(np.bincount(((v['distance']-3000)//500).astype(int))==20)
    for i,(s,g) in enumerate(zip(snappers,graphs)):
        ids,offsets,xy = s.snap(v['xy'])
        np.testing.assert_allclose(xy,v['snapped'],atol=1e-7,rtol=0)
        np.testing.assert_equal(ids,v['roads'][:,i])
        np.testing.assert_equal(offsets,v['offsets'][:,i])
        b = local_bank(g,v,i)
        assert b.graph_hash==g.digest and [t.depart for t in b.trips]==v['times'].tolist()
    bad = dict(v,roads=v['roads'].copy())
    bad['roads'][0,0,0]=-1
    with pytest.raises(ValueError,match='endpoint'):
        local_bank(graphs[0],bad,0)
    area = fixed_area(snappers,201,count=120)
    assert area['area_roads'].shape==(120,5,2)
    assert np.array_equal(np.isnan(area['area_walk_m']),area['area_roads']==-1)


def test_load_plan_spans_all_edits_controls_and_banks():
    rows = [dict(parent=p['parent'],edit=edit) for p in schedule() for edit in EDITS]
    plans = list(load.checks(rows))
    assert len(plans)==402
    assert len({(r['parent'],r['edit']) for r,c,b in plans})==360
    assert len({(c,b) for r,c,b in plans})==16
