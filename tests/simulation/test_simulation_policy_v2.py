import os
import xml.etree.ElementTree as ET

import pytest

from atlus.simulation.graph_v2 import Drawing, Link, compile_graph
from atlus.simulation.policy_v2 import realize
from atlus.simulation.net_v2 import convert, audit_network, check_program, phase_plan
from atlus.simulation.plan_inbound_v2 import POLICIES


def crossing():
    # Two equal full-length major corridors and a separate minor road.
    center = (0,0)
    ends = [(200,0),(0,200),(-200,0),(0,-200)]
    links = [Link(str(a),str(b),(a,b)) for end in ends for a,b in
             [(end,center),(center,end)]]
    links.append(Link('x','y',((200,300),(210,300))))
    return compile_graph(Drawing(tuple(links)))


def test_corridor_and_speed_policy():
    g = crossing()
    v = g.nodes.index((0.,0.))
    p = realize(g,'PFA')
    assert len(set(p.layout.corridor))==3
    assert sum(p.layout.major)==4
    assert set(p.speeds_kmh)=={40}
    assert p.junctions[v]=='priority'
    for code in POLICIES:
        policy = realize(g,code)
        assert set(policy.speeds_kmh)==({30,50} if code[1]=='H' else {40})
        assert (policy.junctions[v]=='traffic_light')==(code[0]=='S')
        assert policy.movement_mask.count(False)==(4 if code[-1]=='R' else 0)
    assert set(realize(g,'LFA').priorities)=={1}
    with pytest.raises(ValueError):
        realize(g,'broken')


def test_dead_end_and_no_treatment():
    g = compile_graph(Drawing((Link('a','b',((0,0),(2,0))),Link('b','a',((2,0),(0,0))))))
    p = realize(g,'SHR')
    assert not p.layout.signals and p.movement_mask==(True,True)
    assert p.junctions==realize(g,'PHR').junctions


def test_forward_exit_with_structural_ban():
    a,b,c = (0,0),(100,0),(200,0)
    links = (Link('a','b',(a,b)),Link('b','a',(b,a)),Link('b','c',(b,c)))
    g = compile_graph(Drawing(links,forbidden=((0,2),)))
    assert all(realize(g,'PFR').movement_mask)


def test_phase_order_independent_of_turns_and_index_assignment():
    a = {0:('e1','e4'),1:('e2','e3'),2:('e2','e4')}
    b = {0:('e2','e4'),1:('e1','e4')}
    def program(links):
        xml = ET.Element('tlLogic',type='static',offset='0',id='4')
        for d,s in phase_plan(links,90):
            ET.SubElement(xml,'phase',state=s,duration=str(d))
        return xml
    base = check_program(program(a),a,90)
    assert check_program(program(b),b,90)=={pair:base[pair] for pair in b.values()}
    with pytest.raises(ValueError):
        phase_plan(a,10)
    xml = program(a)
    xml[0].set('state','GGG')
    with pytest.raises(ValueError,match='conflicting'):
        check_program(xml,a,90)
    xml = program(a)
    xml[0].set('state','rrr')
    with pytest.raises(ValueError,match='Unserved'):
        check_program(xml,a,90)


@pytest.mark.skipif(not os.environ.get('SUMO_HOME'),reason='netconvert required')
def test_compiled_policies_and_rejected_extra_turn(tmp_path):
    g = crossing()
    ref = None
    for code in (*POLICIES,'LFA','S60'):
        p = realize(g,code)
        _,phases = convert(g,p,tmp_path/code)
        if code=='SFA':
            ref = phases
        if code in ('SFR','SHR','SHA'):
            assert phases and all(ref[k]==v for k,v in phases.items())
    path = tmp_path/'PFR'/'base.net.xml'
    tree = ET.parse(path)
    i,j = next(m for m,ok in zip(g.movements,realize(g,'PFR').movement_mask) if not ok)
    ET.SubElement(tree.getroot(),'connection',{'from':f'e{i}','to':f'e{j}',
                                               'fromLane':'0','toLane':'0'})
    tree.write(path)
    with pytest.raises(ValueError,match='extra 1'):
        audit_network(g,realize(g,'PFR'),path)


def test_prepared_routes_keep_unreachable(tmp_path):
    from atlus.simulation.prepare_v2 import write_routes
    from atlus.simulation.routing_v2 import assign, Trip, Bank, Position
    from atlus.simulation.plan_inbound_v2 import read

    a,b,c,d = (0,0),(100,0),(110,0),(100,8)
    g = compile_graph(Drawing((Link('a','b',(a,b)),Link('b','a',(b,a)),
                               Link('b','c',(b,c)),Link('d','c',(d,c)))))
    p = realize(g,'PFA')
    bank = Bank(g.digest,(Trip(Position(0,80),Position(0,40),40,10),
                          Trip(Position(0,80),Position(2,4),25,0)))
    routes = assign(g,p.movement_mask,bank)
    assert routes.routes[0].metres==40
    assert routes.routes[1] is None
    assert write_routes(g,p,bank,routes,tmp_path)==1
    rows = read(tmp_path/'requests.csv')
    assert [r['status'] for r in rows]==['no_path','pending']
    assert len(ET.parse(tmp_path/'routes.xml').getroot())==1


@pytest.mark.skipif(not os.environ.get('SUMO_HOME'),reason='netconvert and SUMO required')
def test_prepare_drawn_map_and_load_without_advancing_time(tmp_path):
    import json
    from atlus.data import file_hash
    from atlus.simulation.experiment import run
    from atlus.simulation.prepare_v2 import prepare
    from atlus.simulation.routing_v2 import Bank, Trip, Position

    g = crossing()
    node = g.nodes.index((0.,0.))
    i,j = [k for k,r in enumerate(g.roads) if node in (r.u,r.v)][:2]
    bank = Bank(g.digest,(Trip(Position(i,50),Position(j,25),100,0),))
    folder = tmp_path/'prepared'
    meta = prepare(g,'SHR',bank,folder)
    assert meta['requests']==1 and meta['no_path']==0
    assert json.loads((folder/'policy.json').read_text())['layout']['signals']==[node]
    for name,digest in meta['files'].items():
        assert file_hash(folder/name)==digest
    run(folder,'sumo',['-n','base.net.xml','-r','routes.xml','--route-steps','0',
                       '--end','0','--xml-validation','never','--time-to-teleport','-1'])
    with pytest.raises(FileExistsError):
        prepare(g,'SHR',bank,folder)
