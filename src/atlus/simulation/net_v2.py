"""Write SUMO plain XML, then check the compiled external topology and controls."""
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

from .experiment import allows, run


def edge_id(i):
    return f'e{i}'


def write_plain(graph, policy, folder):
    if graph.digest != policy.graph_hash:
        raise ValueError('Policy belongs to a different graph')
    nodes = ET.Element('nodes')
    edges = ET.Element('edges')
    turns = ET.Element('connections')
    for i,(x,y) in enumerate(graph.nodes):
        ET.SubElement(nodes,'node',id=str(i),x=str(x),y=str(y),type=policy.junctions[i])
    for i,a in enumerate(graph.arcs):
        points = graph.roads[a.road].points
        if a.reverse:
            points = points[::-1]
        ET.SubElement(edges,'edge',id=edge_id(i),attrib={'from':str(a.u),'to':str(a.v)},
                      shape=' '.join(f'{x},{y}' for x,y in points),length=str(a.length),
                      speed=str(policy.speeds_kmh[i]/3.6),numLanes='1',allow='passenger',
                      priority=str(policy.priorities[i]))
    for (i,j),keep in zip(graph.movements,policy.movement_mask):
        if keep:
            ET.SubElement(turns,'connection',attrib={'from':edge_id(i),'to':edge_id(j)},
                          fromLane='0',toLane='0')
    for name,root in [('nodes',nodes),('edges',edges),('connections',turns)]:
        ET.ElementTree(root).write(folder/(name+'.xml'),encoding='utf8')


def phase_plan(links, cycle):
    """One green per incoming road in canonical order, independent of turn count."""
    approaches = sorted({int(a[1:]) for a,_ in links.values()})
    if not approaches or set(links)!=set(range(len(links))):
        raise ValueError('Incomplete link indices')
    duration,extra = divmod(cycle,len(approaches))
    if duration<9:
        raise ValueError('Cycle too short for protected approaches')
    phases = []
    for k,i in enumerate(approaches):
        green = ''.join('G' if links[j][0]==edge_id(i) else 'r' for j in range(len(links)))
        phases.extend([(duration+int(k<extra)-6,green),(4,green.replace('G','y')),(2,'r'*len(links))])
    return phases


def install_programs(path, cycle):
    """Retain netconvert's signal-to-movement mapping and replace only phase lists."""
    tree = ET.parse(path)
    links = defaultdict(dict)
    for conn in tree.iter('connection'):
        if conn.get('tl') and not conn.get('from').startswith(':'):
            links[conn.get('tl')][int(conn.get('linkIndex'))] = (conn.get('from'),conn.get('to'))
    for program in tree.iter('tlLogic'):
        for phase in program.findall('phase'):
            program.remove(phase)
        for duration,state in phase_plan(links[program.get('id')],cycle):
            ET.SubElement(program,'phase',duration=str(duration),state=state)
    tree.write(path,encoding='utf8',xml_declaration=True)


def check_program(program, links, cycle):
    """One protected approach at a time. Preserve service and clearance per turn."""
    phases = [(float(p.get('duration')),p.get('state')) for p in program.findall('phase')]
    if (program.get('type')!='static' or float(program.get('offset'))!=0 or
            abs(sum(t for t,_ in phases)-cycle)>1e-6 or not links):
        raise ValueError('Unexpected signal timing '+program.get('id'))
    green = defaultdict(float)
    signature = defaultdict(list)
    for k,(duration,state) in enumerate(phases):
        if duration<=0 or set(links)!=set(range(len(state))) or set(state)-set('GgyYr'):
            raise ValueError('Invalid phase')
        active = {links[idx][0] for idx,char in enumerate(state) if char!='r'}
        if len(active)>1:
            raise ValueError('Simultaneous conflicting approaches')
        for idx,char in enumerate(state):
            turn = links[idx]
            signature[turn].append((duration,char))
            if char in 'Gg':
                green[turn] += duration
                yellow,ys = phases[(k+1)%len(phases)]
                red,rs = phases[(k+2)%len(phases)]
                if yellow<4 or ys[idx] not in 'yY' or red<2 or set(rs)!={'r'}:
                    raise ValueError('Missing clearance')
    if set(green)!=set(links.values()):
        raise ValueError('Unserved signal movement')
    if phases != phase_plan(links,cycle):
        raise ValueError('Noncanonical timing')
    return dict(signature)


def audit_network(graph, policy, path):
    expected = {(edge_id(i),edge_id(j)) for (i,j),ok in
                zip(graph.movements,policy.movement_mask) if ok}
    actual,external,signals = set(),set(),defaultdict(dict)
    nodes,programs = {},{}
    for _,e in ET.iterparse(path):
        if e.tag=='edge':
            if e.get('from') is not None:
                eid = e.get('id')
                i = int(eid[1:])
                a = graph.arcs[i]
                lanes = e.findall('lane')
                if (eid!=edge_id(i) or eid in external or (e.get('from'),e.get('to'))!=(str(a.u),str(a.v))
                        or len(lanes)!=1 or not allows(lanes[0])
                        or int(e.get('priority'))!=policy.priorities[i]
                        or abs(float(lanes[0].get('length'))-a.length)>1e-4
                        or abs(float(lanes[0].get('speed'))-policy.speeds_kmh[i]/3.6)>1e-4):
                    raise ValueError('Compiled edge mismatch '+eid)
                external.add(eid)
            e.clear()
        elif e.tag=='connection' and not e.get('from').startswith(':'):
            pair = (e.get('from'),e.get('to'))
            if pair in actual or not allows(e) or e.get('fromLane')!='0' or e.get('toLane')!='0':
                raise ValueError('Invalid compiled connection')
            actual.add(pair)
            node = graph.arcs[int(pair[0][1:])].v
            tl = e.get('tl')
            if policy.junctions[node]=='traffic_light':
                if tl!=str(node):
                    raise ValueError('Lost signal')
                idx = int(e.get('linkIndex'))
                if idx in signals[tl]:
                    raise ValueError('Duplicate signal index')
                signals[tl][idx] = pair
            elif tl is not None:
                raise ValueError('Unexpected signal')
            e.clear()
        elif e.tag=='junction':
            if not e.get('id').startswith(':'):
                nodes[e.get('id')] = e.get('type')
            e.clear()
        elif e.tag=='tlLogic':
            if e.get('id') in programs:
                raise ValueError('Duplicate program')
            programs[e.get('id')] = e
    if len(external)!=len(graph.arcs) or actual!=expected:
        raise ValueError(f'Network mismatch, missing {len(expected-actual)}, extra {len(actual-expected)}')
    want = {str(i) for i,kind in enumerate(policy.junctions) if kind=='traffic_light'}
    if set(programs)!=want or set(signals)!=want:
        raise ValueError('Signal inventory mismatch')
    for i,kind in enumerate(policy.junctions):
        if graph.incoming[i] and graph.outgoing[i] and nodes.get(str(i))!=kind:
            raise ValueError(f'Junction changed {kind} to {nodes.get(str(i))}')
    return {pair:phases for name,prog in programs.items()
            for pair,phases in check_program(prog,signals[name],policy.cycle).items()}


def convert(graph, policy, folder):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    write_plain(graph,policy,folder)
    stats = run(folder,'netconvert',['-n','nodes.xml','-e','edges.xml','-x','connections.xml',
                '-o','base.net.xml','--precision','5','--xml-validation','never',
                '--tls.layout','incoming','--tls.cycle.time',str(policy.cycle),
                '--tls.yellow.time','4','--tls.allred.time','2'],timeout=600)
    if 'traffic_light' in policy.junctions:
        install_programs(folder/'base.net.xml',policy.cycle)
    return stats,audit_network(graph,policy,folder/'base.net.xml')
