"""Phase 2B paired service validation. Leave the Phase 2 archive identity unchanged."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import numpy as np
import shapely as sh

from .r4_demand import Domain, sample, snap
from .r4_layouts import Design, generate, Frame, compile_graph, POLICIES, table, REPORT
from .r4_simulation import digest, protocol, sha, load, simulate, prepare, arguments, run, collect, summarize, dump, horizon

ROOT = Path('dataset/outputs/r4-2b')
SEEDS = tuple(range(46001,46009))
PAIR = ('PFA','SFA')


@lru_cache(None)
def layout(km,side,removed=False):
    drawing = generate(Design('grid',side,km))
    if removed:
        if side!=5:
            raise ValueError('Only the registered center link can be removed')
        links = tuple(l for l in drawing.links if {l.u,l.v}!={'12','17'})
        if len(drawing.links)-len(links)!=2:
            raise ValueError('Wrong edit')
        drawing = replace(drawing,links=links)
    return compile_graph(drawing,Frame(half_m=500*km))


def matched(offers,km,edit):
    anchor = layout(km,5,edit)
    ids,pos,_ = snap(anchor,offers.xy,km*1000)
    if (ids<0).any():
        raise ValueError('Missing anchor')
    lines = np.array([sh.LineString(r.points) for r in anchor.roads])
    xy = sh.get_coordinates(sh.line_interpolate_point(lines[ids],pos)).reshape(-1,2,2)
    result = replace(offers,xy=xy)
    if np.any(result.metres<=0):
        raise ValueError('Coincident matched trip')
    return result


def road_case(g,job,offers):
    spec = dict(**job,graph=g.digest,protocol=digest([protocol(),sha(Path(__file__))]),
                driver=offers.driver,workload='inbound',km2=job['km']**2,horizon=horizon(offers))
    key = digest(spec)
    path = ROOT/(key+'.zip')
    if path.exists():
        return load(path,spec)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        rows,info = prepare(g,offers,.001,job['policy'],folder)
        if not info or any(r['status']!='pending' or max(r['walk_start'],r['walk_end'])>1e-6
                           for r in rows):
            raise ValueError('Unmatched operational endpoint or unreachable control')
        for row in rows:
            row.update(walk_start=0.,walk_end=0.)
        args = arguments(offers.driver)
        j = args.index('-a')
        del args[j:j+2]
        args[args.index('--end')+1] = str(spec['horizon'])
        execution = run(folder,'sumo',args,timeout=900)
        collect(rows,folder,spec['horizon'])
        metrics = summarize(rows)
        table(folder/'ledger.csv',rows)
        result = dict(**spec,**info,key=key,arguments=args,seconds=execution['seconds'],
                      warnings=execution['warnings'],ledger_sha=sha(folder/'ledger.csv'))
        result.update(metrics)
        dump(folder/'result.json',result)
        dump(folder/'inputs.json',dict(job=job,hashes=protocol()))
        archive = folder/'case.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name in ('ledger.csv','result.json','inputs.json','drivers.xml','sumo.log',
                         'trips.xml','stats.xml','summary.xml','netconvert.log'):
                z.write(folder/name,name)
        result = load(archive,spec)
        archive.replace(path)
        return result


def plan():
    for seed in SEEDS:
        for km,n in ((2.5,125),(5.,125),(5.,500)):
            for side,code in product((5,9),PAIR):
                yield from cells(km,side,n,seed,code,False,False)
        for code,removed in product(POLICIES,(False,True)):
            yield from cells(2.5,5,125,seed,code,removed,True)


def cells(km,side,n,seed,policy,removed,edit):
    row = dict(km=km,side=side,offered=n,seed=seed,policy=policy,removed=int(removed))
    yield dict(**row,arm='survivor' if edit else 'corridor',radius=0)
    if edit and not removed and policy in PAIR:
        return  # these area simulations already occur in the spatial contrast
    radii = [500]
    if n==20*km**2:
        # The worst distance to a grid line is half the spacing. For the
        # single removed segment the two remaining perpendiculars suffice.
        maximum = .475*km*1000/(side-1)
        if maximum>250:
            radii.append(250)
        if maximum>500:
            radii.append(1000)
    for radius in radii:
        yield dict(**row,arm='area',radius=radius)


def execute(job):
    km,n,seed = job['km'],job['offered'],job['seed']
    g = layout(km,job['side'],bool(job['removed']))
    domain = Domain.square(km)
    if job['arm']=='area':
        result = simulate(g,domain,'inbound',seed,job['policy'],ROOT,fixed=n,radius=job['radius'])
    else:
        offers = matched(sample(domain,'inbound',seed,n),km,job['arm']=='survivor')
        result = road_case(g,job,offers)
    return dict(**job,**{k:result[k] for k in ('key','graph','protocol','points','routed','driver',
                    'coverage','horizon','seconds','warnings','conversion_warnings')})


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    jobs = list(plan())
    if len({digest(j) for j in jobs})!=len(jobs):
        raise ValueError('Duplicate design')
    table(REPORT/'r4_2b_plan.csv',jobs)
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for i,row in enumerate(pool.map(execute,jobs),1):
            rows.append(row)
            if i%40==0:
                print(i,len(jobs),flush=True)
    if len({r['key'] for r in rows})!=len(jobs):
        raise ValueError('Case collision')
    table(REPORT/'r4_2b_cases.csv',rows)


if __name__=='__main__':
    main()
