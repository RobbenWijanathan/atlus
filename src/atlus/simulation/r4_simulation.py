"""One atomic R4 case. No reads of historic traffic labels."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile
import numpy as np

from .ann_v2_bundle import dump,sha
from .experiment import binary,run
from .geometry import table
from .net_v2 import convert
from .plan_inbound_v2 import POLICIES
from .policy_v2 import realize
from .prepare_v2 import write_routes
from .routing_v2 import Bank,Position,Trip,RouteLedger,assign
from .sumo_v2 import arguments
from .r4_demand import count,sample,snap
from .r4_score import collect,horizon,summarize


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def protocol():
    names = ('r4_demand','r4_simulation','r4_score','policy_v2','graph_v2','routing_v2',
             'prepare_v2','net_v2','sumo_v2','geometry','experiment','plan_inbound_v2')
    return {**{k:sha(Path(__file__).with_name(k+'.py')) for k in names},
            **{k:sha(binary(k)) for k in ('netconvert','sumo')}}


def prepare(g,offers,radius,code,folder):
    n = len(offers.scheduled)
    if g is None:
        ids = np.full((n,2),-1,int)
        pos,walks = np.zeros((n,2)),np.full((n,2),np.inf)
    else:
        ids,pos,walks = snap(g,offers.xy,radius)
    rows,trips,indices = [],[],[]
    for i,d in enumerate(offers.metres):
        a,b = ids[i]
        x,y = pos[i]
        rows.append(dict(id=i,stratum=int(offers.strata[i]),distance=float(d),
                    scheduled=int(offers.scheduled[i]),speed_factor=float(offers.speeds[i]),
                    x0=offers.xy[i,0,0],y0=offers.xy[i,0,1],x1=offers.xy[i,1,0],y1=offers.xy[i,1,1],
                    start=a,end=b,offset_start=x,offset_end=y,
                    walk_start=walks[i,0] if a>=0 else '',walk_end=walks[i,1] if b>=0 else '',
                    status='unsnappable',route_m='',depart=-1,arrival=-1))
        if min(a,b)<0:
            continue
        trips.append(Trip(Position(int(a),x),Position(int(b),y),float(d),int(offers.scheduled[i])))
        indices.append(i)
    if not trips:
        return rows,{}
    policy = realize(g,code)
    bank = Bank(g.digest,tuple(trips))
    routes = assign(g,policy.movement_mask,bank).routes
    for i,route in zip(indices,routes):
        if route is None:
            rows[i]['status'] = 'no_path'
        elif route.metres<=1e-5:
            rows[i]['status'] = 'coincident'
        else:
            rows[i].update(status='pending',route_m=route.metres)
    if not any(r['status']=='pending' for r in rows):
        return rows,{}
    ledger = RouteLedger(g.digest,tuple(r if r and r.metres>1e-5 else None for r in routes))
    write_routes(g,policy,bank,ledger,folder)
    tree = ET.parse(folder/'routes.xml')
    for v in tree.findall('vehicle'):
        i = indices[int(v.get('id'))]
        v.set('id',str(i))
        v.set('speedFactor',f'{offers.speeds[i]:.6f}')
    tree.write(folder/'drivers.xml',encoding='utf8')
    info,_ = convert(g,policy,folder)
    return rows,dict(conversion_warnings=info['warnings'],network_sha=sha(folder/'base.net.xml'),
                     drivers_sha=sha(folder/'drivers.xml'))


def load(path,spec):
    with zipfile.ZipFile(path) as z:
        result = json.loads(z.read('result.json'))
        if (any(result.get(k)!=v for k,v in spec.items()) or z.testzip() is not None
                or sum(result['counts'].values())!=spec['offered']
                or (spec['offered'] and hashlib.sha256(z.read('ledger.csv')).hexdigest()!=result['ledger_sha'])):
            raise ValueError('Invalid R4 archive')
        return result


def simulate(g,domain,workload,seed,policy,root,*,density=None,fixed=None,radius=500,
             absolute=False,timeout=3600):
    """Graph and service polygon share local metre coordinates. None means deliberately empty."""
    if (density is None)==(fixed is None) or policy not in POLICIES:
        raise ValueError('Choose exactly one load rule and a known policy')
    if domain.coverage=='unknown' or (g is None and domain.coverage!='closed'):
        raise ValueError('Cannot infer design failure from incomplete source coverage')
    n = count(domain.km2,density,seed) if fixed is None else fixed
    if not isinstance(n,int) or n<0 or not np.isfinite(radius) or radius<=0:
        raise ValueError('Invalid case')
    boundary = dict(polygon=domain.polygon.wkb_hex,anchor=domain.anchor,coverage=domain.coverage)
    spec = dict(protocol=digest(protocol()),graph=g.digest if g is not None else 'empty',
                domain=digest(boundary),coverage_status=domain.coverage,km2=domain.km2,
                diameter=domain.diameter,seed=seed,policy=policy,workload=workload,offered=n,
                mode='density' if fixed is None else 'fixed',density=density,radius=radius,absolute=absolute)
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    key = digest(spec)
    target = root/(key+'.zip')
    if target.exists():
        return load(target,spec)
    offers = sample(domain,workload,seed,n,absolute)
    end = horizon(offers)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        rows,info = prepare(g,offers,radius,policy,folder)
        if info:
            args = arguments(offers.driver)
            # Avoid per-link sensors for the area endpoint. Keep mandatory trip and safety outputs.
            del args[args.index('-a'):args.index('-a')+2]
            args[args.index('--end')+1] = str(end)
            execution = run(folder,'sumo',args,timeout=timeout)
            info.update(arguments=args,seconds=execution['seconds'],warnings=execution['warnings'])
        collect(rows,folder,end)
        result = {**spec,**info,**summarize(rows),'key':key,'horizon':end,'driver':offers.driver,
                  'acceptance':offers.acceptance,'simulated':bool(info)}
        if rows:
            table(folder/'ledger.csv',rows)
            result['ledger_sha'] = sha(folder/'ledger.csv')
        dump(folder/'inputs.json',dict(boundary=boundary,hashes=protocol()))
        dump(folder/'result.json',result)
        path = folder/'case.zip'
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name in ('inputs.json','result.json','ledger.csv','stats.xml','summary.xml',
                         'netconvert.log','sumo.log','drivers.xml','trips.xml'):
                if (folder/name).exists():
                    z.write(folder/name,name)
        verified = load(path,spec)
        path.replace(target)
        return verified
