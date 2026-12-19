"""Prepare one v2 network and trip ledger without starting a traffic simulation."""
import argparse
from dataclasses import asdict
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from atlus.data import file_hash, write_json
from .demand_v2 import requests
from .geometry import table
from .graph_v2 import from_catalog
from .net_v2 import convert, edge_id
from .plan_inbound_v2 import SPLIT, design, read
from .policy_v2 import realize
from .routing_v2 import Bank, assign, options
from .tiles import catalog


def write_routes(graph, policy, bank, ledger, folder):
    """Validate the ledger before emitting SUMO XML. Preserve unreachable requests."""
    if any(obj.graph_hash!=graph.digest for obj in (policy,bank,ledger)):
        raise ValueError('Mismatched graph')
    if not bank.trips or len(bank.trips)!=len(ledger.routes):
        raise ValueError('Incomplete ledger')
    allowed = {pair for pair,ok in zip(graph.movements,policy.movement_mask) if ok}
    routes = ET.Element('routes')
    rows = []
    for k in sorted(range(len(bank.trips)),key=lambda i:bank.trips[i].depart):
        trip,route = bank.trips[k],ledger.routes[k]
        row = dict(id=k,scheduled=trip.depart,distance=trip.direct,
                   edge_from=trip.start.road,from_m=trip.start.offset,
                   edge_to=trip.end.road,to_m=trip.end.offset,
                   status='no_path',route_m='')
        rows.append(row)
        if route is None:
            continue
        indices = route.arcs
        if not indices or any(pair not in allowed for pair in zip(indices,indices[1:])):
            raise ValueError('Illegal movement')
        distance = math.fsum(graph.arcs[i].length for i in indices[:-1])
        distance += route.arrival_m-route.depart_m
        if (distance<=0 or not math.isclose(distance,route.metres,abs_tol=1e-6)
                or (indices[0],route.depart_m) not in options(graph,trip.start,True)
                or (indices[-1],route.arrival_m) not in options(graph,trip.end,False)):
            raise ValueError('Inconsistent route endpoints or length')
        row.update(status='pending',route_m=distance)
        vehicle = ET.SubElement(routes,'vehicle',id=str(k),depart=str(trip.depart),
                                departPos=f'{route.depart_m:.5f}',arrivalPos=f'{route.arrival_m:.5f}')
        ET.SubElement(vehicle,'route',edges=' '.join(map(edge_id,indices)))
    ET.ElementTree(routes).write(folder/'routes.xml',encoding='utf8')
    table(folder/'requests.csv',rows)
    return len(rows)-len(routes)


def prepare(graph, code, bank, output):
    """Public entry for imported or drawn maps. Never overwrite an earlier attempt."""
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    policy = realize(graph,code)
    ledger = assign(graph,policy.movement_mask,bank)
    stats,phases = convert(graph,policy,output)
    missing = write_routes(graph,policy,bank,ledger,output)
    write_json(output/'graph.json',asdict(graph))
    controls = asdict(policy)
    controls['layout']['signals'] = sorted(policy.layout.signals)
    write_json(output/'policy.json',controls)
    manifest = dict(graph=graph.digest,policy=code,requests=len(bank.trips),no_path=missing,
                    signal_movements=len(phases),conversion=stats,
                    files={p.name:file_hash(p) for p in sorted(output.iterdir()) if p.is_file()})
    write_json(output/'prepared.json',manifest)
    return manifest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('city')
    parser.add_argument('policy')
    parser.add_argument('load',type=int)
    parser.add_argument('output',type=Path)
    parser.add_argument('--bank',type=int,default=1)
    args = parser.parse_args()
    match = next((r for r in design(read(SPLIT)) if
                  (r['city_id'],r['policy'],r['load'],r['bank'])==
                  (args.city,args.policy,args.load,args.bank)),None)
    if match is None:
        parser.error('No such planned development cell')
    graph = from_catalog(next(r for r in catalog() if r['city_id']==args.city))
    full = requests(graph,'inbound',match['request_seed'])
    result = prepare(graph,args.policy,Bank(graph.digest,full.trips[:args.load]),args.output)
    print('Prepared',result['requests'],'requests,',result['no_path'],'unreachable')
