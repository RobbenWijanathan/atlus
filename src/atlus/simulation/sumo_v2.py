"""V2 matched SUMO execution. Each run lives in a fresh attempt directory."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from atlus.data import file_hash, write_json
from .experiment import run
from .geometry import score, table
from .plan_inbound_v2 import read


def factors(seed, n):
    # Fixed per request, even if a different turn policy makes that trip impossible.
    rng = np.random.default_rng([seed, 12073])
    draws = rng.normal(1., .1, n)
    while True:
        bad = (draws < .2) | (draws > 2.)
        if not bad.any():
            return draws
        draws[bad] = rng.normal(1., .1, bad.sum())


def instruments(folder, seed, n):
    folder = Path(folder)
    speeds = factors(seed, n)
    tree = ET.parse(folder/'routes.xml')
    for vehicle in tree.findall('vehicle'):
        vehicle.set('speedFactor', f"{speeds[int(vehicle.get('id'))]:.6f}")
    tree.write(folder/'drivers.xml', encoding='utf8')
    additional = ET.Element('additional')
    ET.SubElement(additional, 'edgeData', id='v2', file='links.xml.gz', period='300',
                  withInternal='true', excludeEmpty='true', speedThreshold='0.1')
    ET.ElementTree(additional).write(folder/'sensors.xml', encoding='utf8')


def arguments(seed):
    return ['-n','base.net.xml','-r','drivers.xml','-a','sensors.xml',
            '--seed',str(seed),'--time-to-teleport','-1','--end','7200',
            '--summary-output','summary.xml','--summary-output.period','60',
            '--tripinfo-output','trips.xml','--tripinfo-output.write-unfinished',
            '--tripinfo-output.write-undeparted','--statistic-output','stats.xml',
            '--no-step-log','--precision','6','--xml-validation','never']


def outcomes(folder):
    rows = read(folder/'requests.csv')
    pending = {r['id']:r for r in rows if r['status']=='pending'}
    for r in rows:
        r['elapsed'] = math.inf
    for t in ET.parse(folder/'trips.xml').findall('tripinfo'):
        if t.get('id') not in pending or (t.get('vaporized') and not (
                t.get('vaporized')=='end' and float(t.get('arrival'))==-1)):
            raise ValueError('Removed, unexpected or duplicated trip')
        r = pending.pop(t.get('id'))
        arrival = float(t.get('arrival'))
        if arrival >= 0:
            r.update(status='arrived', elapsed=(arrival-int(r['scheduled']))/60)
        else:
            r['status'] = 'unfinished' if float(t.get('depart'))>=0 else 'not_inserted'
    if pending:
        raise ValueError('Missing tripinfo records')
    table(folder/'outcomes.csv',rows)
    return score([float(r['distance'])*.0015 for r in rows],[r['elapsed'] for r in rows])


def simulate(folder, cell):
    instruments(folder,cell['driver_seed'],cell['load'])
    input_hashes = {name:file_hash(folder/name) for name in
                    ('base.net.xml','routes.xml','requests.csv','drivers.xml','sensors.xml')}
    execution = run(folder,'sumo',arguments(cell['driver_seed']),timeout=1800)
    stats = ET.parse(folder/'stats.xml')
    if int(stats.find('teleports').get('total')) or int(stats.find('safety').get('collisions')):
        raise ValueError('Incident. Inspect stats.xml and sumo.log')
    points = outcomes(folder)
    write_json(folder/'run.json',dict(cell=cell,inputs=input_hashes,execution=execution,points=points))
