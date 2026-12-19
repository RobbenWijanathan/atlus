"""Separate, versioned follow-up cases that require an explicit per-movement mask."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from .r4_3c import (ROOT,REPORT,identity,digest,sha,table,Domain,sample,settings,signal_ids,
                   version as previous,design,horizon,load,arguments,run,collect,summarize,dump)
from .r4_simulation import snap,Trip,Position,Bank,assign,RouteLedger,write_routes,convert
from .r4_3c_guard import guarded


@lru_cache(None)
def version():
    return {**previous(),**{k:sha(Path(__file__).with_name(k+'.py')) for k in
                           ('r4_3c_guard','r4_3c_corrected','r4_3c_scale')}}


def corrected():
    for prior in design():
        row = prior.copy()
        g,p,_ = guarded(row['name'],row['rule'])
        controls = digest(settings(p))
        if controls!=row['controls']:
            row.update(controls=controls,protocol=digest(version()),purpose='guard')
            attrs = identity(row)
            del attrs['key']
            row['key'] = digest(attrs)
        yield prior,row


def prepare(g,offers,radius,policy,folder):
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



def execute(row):
    spec = identity(row)
    g,p,_ = guarded(row['name'],row['rule'])
    if digest(version())!=spec['protocol'] or digest(settings(p))!=spec['controls']:
        raise ValueError('Guard identity mismatch')
    path = ROOT/(row['key']+'.zip')
    if path.exists():
        return load(path,spec)
    offers = sample(Domain.square(row['km']),row['workload'],row['seed'],row['offered'])
    end = horizon(offers)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        rows,info = prepare(g,offers,row['radius'],p,folder)
        if not info:
            raise ValueError('Missing traffic')
        args = arguments(offers.driver)
        j = args.index('-a')
        del args[j:j+2]
        args[args.index('--end')+1] = str(end)
        runinfo = run(folder,'sumo',args,timeout=1800)
        collect(rows,folder,end)
        result = {**spec,**info,**summarize(rows),'horizon':end,'driver':offers.driver,
                  'seconds':runinfo['seconds'],'warnings':runinfo['warnings'],'signals':len(signal_ids(p)),
                  'lane_km':sum(a.length for a in g.arcs)/1000,'arguments':args}
        table(folder/'ledger.csv',rows)
        result['ledger_sha'] = sha(folder/'ledger.csv')
        dump(folder/'inputs.json',dict(source=version(),settings=settings(p),request=spec))
        dump(folder/'result.json',result)
        archive = folder/'case.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for leaf in ('inputs.json','result.json','ledger.csv','drivers.xml','trips.xml','stats.xml',
                         'base.net.xml','netconvert.log','sumo.log','summary.xml'):
                z.write(folder/leaf,leaf)
        verified = load(archive,spec)
        archive.replace(path)
        return verified




def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    plans = list(corrected())
    table(REPORT/'r4_3c_corrected_plan.csv',[dict(**r,prior=a['key']) for a,r in plans])
    unique = {r['key']:r for _,r in plans if r['purpose']=='guard'}
    print(len(unique),sum(r['offered'] for r in unique.values()),flush=True)
    with ProcessPoolExecutor(2) as pool:
        tasks = [pool.submit(execute,r) for r in sorted(unique.values(),key=lambda r:-r['offered'])]
        for i,f in enumerate(as_completed(tasks),1):
            f.result()
            if i%20==0:
                print(i,flush=True)


if __name__=='__main__':
    main()
