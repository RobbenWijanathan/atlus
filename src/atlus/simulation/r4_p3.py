"""Versioned Phase 3 development panel. All paths relative to the surrogate root."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

from .r4_p3_controls import WIDTH,graph,policy,signal_ids,convert,REPORT,table
from .r4_demand import Domain,sample
from .r4_simulation import prepare,protocol,digest,sha,load,arguments,run,horizon,collect,summarize,dump

ROOT = Path('dataset/outputs/r4-phase3')
BANKS = tuple(range(48001,48009))
LOADS = (125,500,1000,2000)
CAL = tuple(k for k in WIDTH if k!='removal')
EDIT = dict(base=('PFA','SFA','SHA'),infill=('PFA','SFA','spaced','spaced300','keep_flat','S60'),
            removal=('PFA','SFA','SHA','keep_flat','keep_hierarchy'))


@lru_cache(None)
def version():
    sources = {k:sha(Path(__file__).with_name(k+'.py')) for k in
               ('r4_p3','r4_p3_controls','r4_layouts','r4_2b','ann_v2_r3_edits')}
    return {**protocol(),**sources}


@lru_cache(None)
def effective(name,rule):
    p = policy(name,rule)
    return dict(junctions=p.junctions,priorities=p.priorities,speeds=p.speeds_kmh,
                mask=p.movement_mask,cycle=p.cycle if signal_ids(p) else None)


def design():
    cells = {}
    for s in BANKS:
        for name,rules in EDIT.items():
            for rule in rules:
                cells[name,rule,s,125] = 'edit'
    for name,s,n in product(CAL,BANKS[:2],LOADS):
        rules = ('PFA','spaced','SFA') if name=='infill' else ('PFA','spaced')
        for rule in rules:
            k = name,rule,s,n
            cells[k] = 'edit+calibration' if k in cells else 'calibration'
    rows = []
    for (name,rule,s,n),purpose in cells.items():
        attrs = dict(protocol=digest(version()),graph=graph(name).digest,km=WIDTH[name],
                     controls=digest(effective(name,rule)),workload='inbound',seed=s,offered=n,
                     radius=500,coverage_status='closed')
        rows.append(dict(name=name,rule=rule,purpose=purpose,key=digest(attrs),**attrs))
    return rows


def identity(row):
    return {k:v for k,v in row.items() if k not in ('name','rule','purpose')}


def execute(row):
    spec = identity(row)
    name,rule = row['name'],row['rule']
    if spec['protocol']!=digest(version()) or spec['controls']!=digest(effective(name,rule)):
        raise ValueError('Protocol drift')
    path = ROOT/(row['key']+'.zip')
    if path.exists():
        return load(path,spec)
    g,p = graph(name),policy(name,rule)
    domain = Domain.square(row['km'])
    offers = sample(domain,row['workload'],row['seed'],row['offered'])
    end = horizon(offers)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        # Frozen R4 routing minimizes legal distance and uses only the turn mask.
        # Prepare once with the base rule and recompile for custom controls.
        if p.movement_mask!=policy(name,p.code).movement_mask:
            raise ValueError('Incompatible movement mask')
        rows,info = prepare(g,offers,row['radius'],p.code,folder)
        if not info:
            raise ValueError('No operational exposure in calibration panel')
        if effective(name,rule)!=effective(name,p.code):
            stats,_ = convert(g,p,folder)
            info.update(conversion_warnings=stats['warnings'],network_sha=sha(folder/'base.net.xml'))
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
        dump(folder/'inputs.json',dict(source=version(),settings=effective(name,rule),request=spec))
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
    rows = design()
    ROOT.mkdir(exist_ok=True,parents=True)
    table(REPORT/'r4_p3_plan.csv',rows)
    unique = {}
    for row in rows:
        unique.setdefault(row['key'],row)
    print(len(rows),len(unique),flush=True)
    # Interleave expensive cases early to reduce tail latency.
    failures = []
    with ProcessPoolExecutor(3) as pool:
        active = {pool.submit(execute,r):r for r in sorted(unique.values(),key=lambda x:-x['offered'])}
        for i,task in enumerate(as_completed(active),1):
            try:
                task.result()
            except Exception as exc:
                failures.append((active[task]['key'],str(exc)))
                print(failures[-1],flush=True)
            if i%20==0:
                print(i,len(unique),flush=True)
    if failures:
        raise RuntimeError(failures)


if __name__=='__main__':
    main()
