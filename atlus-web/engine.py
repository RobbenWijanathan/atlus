"""C1 inference and SUMO. Docker uses only in-repository runtime assets."""
import os, sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
from workspace import ROOT
PACKAGED = os.environ.get('ATLUS_PACKAGED') == '1'
RUNTIME = HERE/'runtime'
OUT = ROOT / 'atlus-surrogate/dataset/outputs'
C1 = OUT / 'c1'
GROUP = C1 / 'ann/restored/fit-200/study/group'
sys.dont_write_bytecode = True
if PACKAGED:
    sys.path.insert(0, str(HERE.parent/'src'))
else:
    sys.path[:0] = [str(ROOT/'atlus-pre-c2/src')] + [
        str(OUT/p) for p in ('ann-env','traffic-index-env','simulation-env')
    ]
if os.name=='nt':
    os.environ['SUMO_HOME'] = str(OUT/'simulation-env/sumo')
else:
    import sumo
    os.environ['SUMO_HOME']=str(Path(sumo.__file__).parent)
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from atlus.simulation import c1_score as score, c1_graphs as graphs, c1_simulate as sim
from atlus.simulation.c1_plan import seed, DENSITY, FAMILIES
graphs.CACHE = C1/'graphs'
graphs.ROOT = C1
score.torch.set_num_threads(2)
def read(p):
    return json.loads(p.read_bytes())
def load():
    if PACKAGED:
        tags = [arm+'-'+kind for arm in ('real','synthetic','mixed') for kind in 'NGCT']
        return {tag:score.Scorer(RUNTIME/'models'/tag) for tag in tags}
    return {p.parent.parent.name+'-'+p.parent.name[0]: score.Scorer(p)
            for p in sorted(GROUP.glob('*/*/inference'))}

from time import perf_counter as clock
import re, subprocess
from atlus.simulation.experiment import binary

PLAN = read(RUNTIME/'maps.json') if PACKAGED else {r['id']:r for r in read(C1/'plan.json') if r['split']=='validation'}

def generate(family, side, km, number, redundancy=.8, crossings=None, one_way=.02):
    if not (family in FAMILIES and type(side) is int and 5<=side<=25 and 1<=km<=5
            and type(number) is int and 0<=number<=999999 and 0<=redundancy<=1 and 0<=one_way<=1
            and (crossings is None or type(crossings) is int and 1<=crossings<=side)):
        raise ValueError('Invalid layout settings')
    # Keep the original request bank fixed when testing connectivity changes.
    baseline=dict(family=family,side=side,km=km,seed=number,redundancy=.8,
                  crossings=max(2,side//2),one_way=.02)
    key='web-'+json.dumps(baseline,sort_keys=True)
    design=dict(baseline,redundancy=redundancy,one_way=one_way,
                crossings=baseline['crossings'] if crossings is None else crossings)
    return dict(kind='synthetic',km=km,design=design,area=km**2,
                seeds=[seed(key+'/bank/'+str(i)) for i in range(2)],
                loads=[max(32,round(50*km))*m for m in DENSITY])

def packaged_graph(row):
    import gzip, hashlib
    from atlus.simulation.graph_v2 import Graph, Frame, Road, Arc
    from atlus.simulation.r4_demand import Domain
    raw = (RUNTIME/'graphs'/(row['id']+'.json.gz')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['sha']:
        raise ValueError('Map data mismatch: '+row['id'])
    doc = json.loads(gzip.decompress(raw))
    def freeze(seq):
        return tuple(map(tuple,seq))
    doc['frame']['center']=tuple(doc['frame']['center'])
    doc['frame']=Frame(**doc['frame'])
    for field in ('nodes','incoming','outgoing','movements'):
        doc[field]=freeze(doc[field])
    for road in doc['roads']:
        road['points']=freeze(road['points'])
        road['arcs']=tuple(road['arcs'])
    doc['roads']=tuple(Road(**r) for r in doc['roads'])
    doc['arcs']=tuple(Arc(**a) for a in doc['arcs'])
    return Graph(**doc),Domain.square(row['km'])

def network(row):
    if PACKAGED and 'id' in row:
        return packaged_graph(row)
    if row['kind']=='grown':
        import street_map
        return street_map.network(row)
    if row['kind']=='city':
        import city
        return city.network(row)
    if row['kind']=='metro':
        import metro
        return metro.network(row)
    if row['kind']=='spatial':
        import spatial
        return spatial.network(row)
    if 'id' in row:
        return graphs.read_graph(row,read(graphs.paths(row)[0]))
    drawing,dom=graphs.drawing(row)
    return graphs.compile_graph(drawing,graphs.Frame(half_m=500*row['km'])),dom

def predict(models,g,domain,pattern,n):
    start=clock()
    x=np.asarray([score.context(domain.km2,n,score.PATTERNS.index(pattern))])
    f=score.features(g,domain)
    mid=clock()
    base=score.torch.tensor([score.estimate(g,domain,pattern)],dtype=score.torch.float32)/100
    timing=dict(features=mid-start,routing=clock()-mid)
    values={}
    for name,m in models.items():
        t=clock()
        values[name]=m.predict_prepared(x,f,base)[0].tolist()
        timing[name]=clock()-t
    return dict(pred=values,timing=timing,total=clock()-start)

def simulate(g,domain,pattern,n,bank,notify=lambda *args:None):
    """C1 conversion, distance remapping, 1800s extension and original cutoff scoring."""
    start=clock()
    with sim.TemporaryDirectory(dir=None if PACKAGED else HERE) as folder:
        wd=Path(folder)
        offers=sim.sample(domain,pattern,bank,n)
        rows,info=sim.prepare(g,offers,500,'PFA',wd)
        if not info:
            raise ValueError('No routable requests. Try another map.')
        net,(old,new,turns,_),_=sim.audit_conversion(g,wd,'PFA')
        drivers=sim.ET.parse(wd/'drivers.xml').getroot()
        for r in rows:
            if r['status']=='pending':
                r['status']='unfinished'
        expected=sim.remap(drivers,rows,old,new,turns)
        for obj,name in ((net,'base.net.xml'),(drivers,'drivers.xml')):
            sim.ET.ElementTree(obj).write(wd/name,encoding='utf-8')
        cut=sim.horizon(offers)
        end=cut+1800
        args=sim.arguments(offers.driver)
        j=args.index('-a')
        del args[j:j+2]
        args[args.index('--end')+1]=str(end)
        t=clock()
        notify(0,end)
        with (wd/'sumo.log').open('wb') as log, subprocess.Popen(
            [str(binary('sumo')),*args],cwd=wd,stdout=log,stderr=subprocess.STDOUT) as proc:
            try:
                while proc.poll() is None:
                    if clock()-t>240:
                        raise TimeoutError('SUMO exceeded four minutes')
                    try:
                        data=(wd/'summary.xml').read_bytes()
                        stamps=re.findall(rb'<step time="([0-9.]+)"',data)
                        if stamps: notify(int(float(stamps[-1])),end)
                    except OSError:
                        pass
                    time.sleep(.12)
                if proc.returncode: raise ValueError('SUMO could not run this network')
            finally:
                if proc.poll() is None: proc.kill()
        elapsed=clock()-t
        scores=sim.measure(wd,rows,expected,cut,end)
        return dict(service=scores['points'],completion=scores['completion'],counts=scores['counts'],
                    seconds=elapsed,total=clock()-start,seed=bank,offered=n,end=end)
