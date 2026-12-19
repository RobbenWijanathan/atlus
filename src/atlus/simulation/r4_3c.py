"""Infrastructure panel. Reuse matched 3B cases, keep new archives separate."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import zipfile

from .r4_3c_controls import MAPS,EDITS,RULES,case,settings,WIDTH,REPORT,realize,convert,signal_ids
from .r4_3b import SEEDS,GRID
from .r4_p3 import (version as base_version,ROOT as BASE,identity,digest,sha,table,Domain,sample,
                    horizon,load,prepare,arguments,run,collect,summarize,dump)
from .plan_inbound_v2 import read

ROOT = Path('dataset/outputs/r4-phase3c')
CROSS = ('base','infill','irregular1','irregular2')


@lru_cache(None)
def version():
    return {**base_version(),**{k:sha(Path(__file__).with_name(k+'.py'))
                              for k in ('r4_3c','r4_3c_controls','r4_3b')}}


def schedule():
    for name in (*MAPS,*EDITS):
        for rule in (('combined','keep') if name in EDITS else RULES):
            yield name,rule,'inbound',GRID
            if name in CROSS and rule in ('PFA','spaced','combined'):
                yield name,rule,'cross',(125,1000,2000,4000)


def design():
    old = json.loads((REPORT/'r4_3b_manifest.json').read_bytes())
    for leaf in ('r4_3b_plan.csv','r4_3b_labels.csv'):
        if sha(REPORT/leaf)!=old['files'][leaf]:
            raise ValueError('Legacy index drift')
    prev = {r['key'] for r in read(REPORT/'r4_3b_plan.csv')}
    rows = []
    for name,rule,w,loads in schedule():
        g,p,_ = case(name,rule)
        km = WIDTH[EDITS[name][0] if name in EDITS else name]
        for seed,n in product(SEEDS,loads):
            attrs = dict(protocol=digest(base_version()),graph=g.digest,km=km,controls=digest(settings(p)),
                         workload=w,seed=seed,offered=n,radius=500,coverage_status='closed')
            reused = digest(attrs) in prev
            if not reused:
                attrs['protocol'] = digest(version())
            rows.append(dict(name=name,rule=rule,purpose='3b' if reused else '3c',key=digest(attrs),**attrs))
    return rows


def execute(row):
    spec = identity(row)
    name,rule = row['name'],row['rule']
    if spec['protocol']!=digest(version()) or spec['controls']!=digest(settings(case(name,rule)[1])):
        raise ValueError('Protocol drift')
    path = ROOT/(row['key']+'.zip')
    if path.exists():
        return load(path,spec)
    g,p,_ = case(name,rule)
    domain = Domain.square(row['km'])
    offers = sample(domain,row['workload'],row['seed'],row['offered'])
    end = horizon(offers)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        # Frozen R4 routing minimizes legal distance and uses only the turn mask.
        # Prepare once with the base rule and recompile for custom controls.
        if p.movement_mask!=realize(g,p.code).movement_mask:
            raise ValueError('Incompatible movement mask')
        rows,info = prepare(g,offers,row['radius'],p.code,folder)
        if not info:
            raise ValueError('No operational exposure in calibration panel')
        if settings(case(name,rule)[1])!=settings(realize(g,p.code)):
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
        dump(folder/'inputs.json',dict(source=version(),settings=settings(case(name,rule)[1]),request=spec))
        dump(folder/'result.json',result)
        archive = folder/'case.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for leaf in ('inputs.json','result.json','ledger.csv','drivers.xml','trips.xml','stats.xml',
                         'base.net.xml','netconvert.log','sumo.log','summary.xml'):
                z.write(folder/leaf,leaf)
        verified = load(archive,spec)
        archive.replace(path)
        return verified



def ready(row):
    if row['purpose']=='3b':
        return load(BASE/(row['key']+'.zip'),identity(row))
    return execute(row)


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows = design()
    table(REPORT/'r4_3c_plan.csv',rows)
    unique = {r['key']:r for r in rows}
    print(len(rows),len(unique),sum(r['purpose']=='3c' for r in unique.values()),flush=True)
    failures = []
    with ProcessPoolExecutor(5) as pool:
        tasks = {pool.submit(ready,r):r for r in sorted(unique.values(),key=lambda x:-x['offered'])}
        for i,f in enumerate(as_completed(tasks),1):
            if f.exception():
                r = tasks[f]
                failures.append(r['key'])
                print(r['name'],r['rule'],r['offered'],repr(f.exception()),flush=True)
            if i%50==0:
                print(i,len(unique),len(failures),flush=True)
    if failures:
        raise RuntimeError(failures)


if __name__=='__main__':
    main()
