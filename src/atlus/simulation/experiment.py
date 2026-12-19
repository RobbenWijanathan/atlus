"""E0 passenger movement audit for a pinned corridor extract."""
from collections import defaultdict
from pathlib import Path
import os
import subprocess
import time
import xml.etree.ElementTree as ET

from atlus.data import write_json
from .spatial import map_network


def mph(value):
    return value * 0.44704


def binary(name):
    return Path(os.environ['SUMO_HOME']) / 'bin' / (name + ('.exe' if os.name == 'nt' else ''))


def run(folder, name, args, timeout=180):
    cmd = [str(binary(name)), *args]
    started = time.monotonic()
    result = subprocess.run(cmd, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors='replace', timeout=timeout)
    (folder / (name + '.log')).write_text(result.stdout, encoding='utf8')
    result.check_returncode()
    return dict(command=cmd, seconds=round(time.monotonic() - started, 3),
                warnings=result.stdout.count('Warning:'))


def allows(element):
    allowed = element.get('allow', 'all').split()
    denied = element.get('disallow', '').split()
    return bool({'passenger', 'all'} & set(allowed)) and not {'passenger', 'all'}.intersection(denied)


def passenger_links(net):
    permitted = {(e.get('id'), lane.get('index')) for e in net.findall('edge')
                 for lane in e.findall('lane') if allows(lane)}
    links = defaultdict(list)
    for link in net.findall('connection'):
        a, b = link.get('from'), link.get('to')
        if ((a, link.get('fromLane')) in permitted and (b, link.get('toLane')) in permitted
                and allows(link)):
            links[a, b].append(link.attrib)
    return dict(links)


def evaluate(planned, observed, incidents):
    return bool(planned) and planned == observed and incidents == 0


def extend(route, edges, neighbors, before):
    """Keep the vehicle's start and finish away from short signal approach stubs."""
    for _ in range(12):
        anchor = route[0 if before else -1]
        if float(edges[anchor].find('lane').get('length')) >= 8:
            return
        options = [k for k in neighbors[anchor] if k not in route]
        if not options:
            raise ValueError(f'No approach to {anchor}')
        name = edges[anchor].get('name')
        best = min(options, key=lambda k: (edges[k].get('name') != name, k))
        route.insert(0 if before else len(route), best)
    raise ValueError('No usable probe boundary')


def probe(folder, routes):
    root = ET.Element('routes')
    for i, (key, path) in enumerate(routes.items()):
        vehicle = ET.SubElement(root, 'vehicle', id=key, depart=str(i * 300), departLane='best')
        ET.SubElement(vehicle, 'route', edges=' '.join(path))
    ET.ElementTree(root).write(folder / 'probes.rou.xml')
    execution = run(folder, 'sumo', [
        '-n', 'base.net.xml', '-r', 'probes.rou.xml', '--seed', '101', '--no-step-log',
        '--end', str(len(routes) * 300), '--tripinfo-output', 'trips.xml',
        '--vehroute-output', 'actual.xml', '--statistic-output', 'statistics.xml',
        '--xml-validation', 'never'])
    actual = {v.get('id'): v.find('route').get('edges').split()
              for v in ET.parse(folder / 'actual.xml').findall('vehicle') if v.get('arrival')}
    stats = ET.parse(folder / 'statistics.xml')
    teleports = int(stats.find('teleports').get('total'))
    collisions = int(stats.find('safety').get('collisions'))
    trips = ET.parse(folder / 'trips.xml').findall('tripinfo')
    late = [v.get('id') for v in trips if float(v.get('arrival')) >=
            (int(v.get('id')[1:]) + 1) * 300 or v.get('vaporized')]
    return dict(requested=len(routes), arrived=len(actual), teleports=teleports,
                collisions=collisions, late_or_removed=late, execution=execution,
                passed=evaluate(routes, actual, collisions + teleports + len(late)))


def experiment(site, source, folder, reviewed):
    folder.mkdir()
    conversion = run(folder, 'netconvert', [
        '--osm-files', str(source.resolve()), '--lefthand', str(site['side'] == 'left').lower(),
        '--keep-edges.by-vclass', 'passenger', '--output.original-names', '--output.street-names',
        '--no-turnarounds', '--xml-validation', 'never', '--aggregate-warnings', '1000',
        *(['--osm.turn-lanes', '--tls.guess-signals'] if reviewed else []),
        '--output-file', 'base.net.xml'])
    net = ET.parse(folder / 'base.net.xml').getroot()
    edges = {e.get('id'): e for e in net.findall('edge') if not e.get('function')}
    links = passenger_links(net)
    prev, after = defaultdict(list), defaultdict(list)
    for a, b in links:
        if a in edges and b in edges:
            prev[b].append(a)
            after[a].append(b)
    signals = {t.get('id'): [p.get('state') for p in t.findall('phase')] for t in net.findall('tlLogic')}
    routes, audit, faults = {}, [], []
    targets = set(site['junctions'])
    types = {j.get('id'): j.get('type') for j in net.findall('junction') if j.get('id') in targets}
    for m in site['movements']:
        a, b = m['from'], m['to']
        if edges[a].get('to') != m['junction'] or edges[b].get('from') != m['junction']:
            raise ValueError(f'Changed junction mapping {m}')
        lanes = links.get((a, b), [])
        if bool(lanes) != (m['restriction'] is None):
            faults.append([a, b, 'permission mismatch'])
        row = dict(m, connections=lanes, probe=None)
        if lanes and not m['restriction']:
            key = 'p' + str(len(routes))
            path = [a, b]
            extend(path, edges, prev, True)
            extend(path, edges, after, False)
            routes[key] = path
            row['probe'] = key
            if reviewed:
                for lane in lanes:
                    states = signals.get(lane.get('tl'), [])
                    if not any(s[int(lane['linkIndex'])] in 'gG' for s in states):
                        faults.append([a, b, 'no green'])
        audit.append(row)
    declared = {(m['from'], m['to']) for m in site['movements']}
    extra = [(a, b) for a, b in links if a in edges and b in edges
             and edges[a].get('to') in targets and (a, b) not in declared]
    if extra:
        faults.append(['unreviewed movements', extra])
    if reviewed and (set(types) != targets or any(not t.startswith('traffic_light') for t in types.values())):
        faults.append('missing signal group')
    if reviewed:
        # These three single-junction controllers use one link per request.
        for j in targets:
            node = net.find(f"junction[@id='{j}']")
            conflicts = {int(r.get('index')): r.get('foes')[::-1] for r in node.findall('request')}
            for state in signals.get('GS_' + j, []):
                if len(conflicts) != len(state):
                    raise ValueError('Cannot align signal links to junction requests')
                protected = [i for i, light in enumerate(state) if light == 'G']
                if any(conflicts[i][k] == '1' for i in protected for k in protected):
                    faults.append([j, 'conflicting protected movements', state])
    write_json(folder / 'movements.json', audit)
    through = map_network(site, source, folder, edges, routes)
    for path in through:
        routes['p' + str(len(routes))] = path
    result = probe(folder, routes)
    return dict(conversion=conversion, total_edges=len(edges), junction_types=types,
                faults=faults, probes=result, passed=not faults and result['passed'])
