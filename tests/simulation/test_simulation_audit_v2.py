from collections import Counter
import gzip
import json
import xml.etree.ElementTree as ET

import pytest

from atlus.simulation.acquire_v2 import panel, name
from atlus.simulation.audit_v2 import (
    independent_scores, read_score, summary, telemetry, validate_pairs
)
from atlus.simulation.geometry import table
from atlus.simulation.sumo_v2 import outcomes, factors


def test_panel_pairing_and_membership():
    cells = panel()
    assert len({name(c) for c in cells})==len(cells)==42
    assert sum(c['load'] for c in cells)==156000
    assert all(c['engine']==c['bank']==1 for c in cells)
    for city in {c['city_id'] for c in cells}:
        group = [c for c in cells if c['city_id']==city]
        assert len({(c['driver_seed'],c['request_seed']) for c in group})==1
        assert {'PFA','LFA','SFA'} <= {c['policy'] for c in group if c['load']==4000}
    assert (factors(1,1000)==factors(1,4000)[:1000]).all()


def test_horizon_status_and_accounting(tmp_path):
    trips = ET.Element('tripinfos')
    for i,depart,arrival in [(0,45,270),(1,100,-1),(2,-1,-1)]:
        ET.SubElement(trips,'tripinfo',id=str(i),depart=str(depart),arrival=str(arrival),
                      duration=str(7200-depart),speedFactor='1',vaporized='end' if i else '')
    ET.ElementTree(trips).write(tmp_path/'trips.xml')
    rows = [dict(id=i,scheduled=0,edge_from=0,from_m=0,edge_to=1,to_m=1,distance=3000,
                 status='pending' if i<3 else 'no_path') for i in range(4)]
    table(tmp_path/'requests.csv',rows)
    (tmp_path/'stats.xml').write_text(
        '<statistics><vehicles loaded="3" inserted="2" running="1" waiting="1"/>'
        '<teleports total="0"/><safety collisions="0"/></statistics>')
    demand = {str(i):('0','0','0','1','1','3000') for i in range(4)}
    routes = {str(i):('0','1','e0 e1','1') for i in range(3)}
    points = outcomes(tmp_path)
    assert points==25
    def audit(value):
        return independent_scores(tmp_path,dict(load=4),demand,routes,value)
    assert audit(points)==Counter(arrived=1,unfinished=1,not_inserted=1,no_path=1)
    with pytest.raises(ValueError,match='Score'):
        audit(26)
    trips[1].set('duration','100')
    ET.ElementTree(trips).write(tmp_path/'trips.xml')
    with pytest.raises(ValueError,match='before horizon'):
        audit(points)
    trips[1].set('vaporized','collision')
    ET.ElementTree(trips).write(tmp_path/'trips.xml')
    with pytest.raises(ValueError):
        outcomes(tmp_path)
    trips.remove(trips[1])
    ET.ElementTree(trips).write(tmp_path/'trips.xml')
    with pytest.raises(ValueError,match='Missing'):
        outcomes(tmp_path)


def test_pair_checks():
    a,b,r = [dict(policy=k) for k in ('PFA','SFA','PFR')]
    light = (a,{'0':'a'},{'0':('x',1)})
    validate_pairs([light,(b,{'0':'a','1':'b'},{'0':('x',1)}),(r,{'0':'a'}, {})])
    for other in [(b,{'0':'c'},{}),(b,{'0':'a'},{'0':('y',1)}),(r,{'0':'a'},{'0':('y',2)})]:
        with pytest.raises(ValueError,match='Unpaired'):
            validate_pairs([light,other])


def test_link_telemetry(tmp_path):
    xml = ET.Element('data')
    for start in range(0,7200,300):
        it = ET.SubElement(xml,'interval',begin=str(start),end=str(start+300))
        ET.SubElement(it,'edge',id=':0_1',distance='600',sampledSeconds='300',waitingTime='30',
                      arrived='1' if start==300 else '0',departed='1' if start==0 else '0')
    def check():
        (tmp_path/'links.xml.gz').write_bytes(gzip.compress(ET.tostring(xml)))
        return telemetry(tmp_path,Counter(arrived=1))
    assert check()[1]==dict(begin=300,accumulation=1,production_mps=2,halting=.1,arrivals=1,departures=0)
    xml.remove(xml[-1])
    with pytest.raises(ValueError,match='coverage'):
        check()


def test_clearance_and_standstill(tmp_path):
    xml = ET.Element('summary')
    for t in range(0,7200,60):
        ET.SubElement(xml,'step',time=str(t),running='1',waiting='0',halting='1',meanSpeed='0',
                      collisions='0',teleports='0',discarded='0')
    def check():
        ET.ElementTree(xml).write(tmp_path/'summary.xml')
        return summary(tmp_path,Counter(unfinished=1))
    assert check()['standstill']==1
    xml[-1].set('halting','0')
    assert check()['standstill']==0
    xml[-1].set('waiting','5')
    with pytest.raises(ValueError,match='clearance'):
        check()


def test_missing_result_and_changed_seed(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_score(tmp_path,{})
    (tmp_path/'run.json').write_text(json.dumps(dict(cell=dict(driver_seed=10))))
    with pytest.raises(ValueError,match='configuration'):
        read_score(tmp_path,dict(driver_seed=2))

def test_duplicate_trip_and_missing_sensor(tmp_path):
    rows = [dict(id=0,scheduled=0,distance=3000,status='pending')]
    table(tmp_path/'requests.csv',rows)
    duplicate = '<tripinfo id="0" depart="0" arrival="300"/>'
    (tmp_path/'trips.xml').write_text('<tripinfos>'+duplicate*2+'</tripinfos>')
    with pytest.raises(ValueError,match='duplicated'):
        outcomes(tmp_path)
    with pytest.raises(FileNotFoundError):
        telemetry(tmp_path,Counter())


def test_warning_evidence_must_match_network(tmp_path):
    from atlus.data import file_hash, write_json
    from atlus.simulation.audit_v2 import warnings
    from atlus.simulation.warnings_v2 import log_path
    folder = tmp_path/'city'/'network-PFA'
    folder.mkdir(parents=True)
    net = folder/'base.net.xml'
    net.write_text('<net/>')
    output = log_path(folder)
    output.mkdir(parents=True)
    log = output/'netconvert.log'
    log.write_text("Warning: Connection 'e4_0->e102_0' near junction '7'.\nSuccess.\n")
    write_json(output/'check.json',dict(log=file_hash(log),network=file_hash(net)))
    assert warnings(folder)[:2]==({4,102},{7})
    log.write_text('Success.')
    with pytest.raises(ValueError,match='mismatch'):
        warnings(folder)


def test_phase_intervention_keeps_entire_cycle():
    from atlus.simulation.phase_v2 import rotate
    net = ET.Element('net')
    ET.SubElement(net,'connection',{'tl':'17','from':'e1','to':'e2','linkIndex':'1'})
    program = ET.SubElement(net,'tlLogic',id='17')
    for state,duration in zip(['Gr','yr','rr','rG','ry','rr'],[39,4,2]*2):
        ET.SubElement(program,'phase',state=state,duration=str(duration))
    before = list(program)
    rotate(net,'17',('e1','e2'))
    assert list(program)==before[3:]+before[:3]
    with pytest.raises(ValueError,match='distinct'):
        rotate(net,'17',('e1','e2'))
