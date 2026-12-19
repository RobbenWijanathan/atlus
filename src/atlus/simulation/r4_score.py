"""R4 service ledger and balanced aggregation. Seconds, metres, 0–100 points."""
from collections import Counter, defaultdict
from itertools import product
import math
import xml.etree.ElementTree as ET
import numpy as np

from .r4_demand import BANDS, DENSITIES
from .plan_inbound_v2 import POLICIES

CUTOFFS = (3,4,5)
BACKLOG_AT = 4200


def horizon(offers):
    # Strictly beyond the last deadline, including integer-valued deadlines.
    return max(BACKLOG_AT+1,1+int(3600+.09*max(offers.metres,default=0)),
               1+int(np.max(offers.scheduled+.45*offers.metres,initial=0)))


def utility(metres,seconds,c=4):
    if not math.isfinite(metres) or metres<=0 or math.isnan(seconds) or seconds<0 or c<=1:
        raise ValueError('Invalid service inputs')
    return 100*max(0.,min(1.,(c-seconds/(.09*metres))/(c-1)))


def collect(rows,folder,end):
    pending = {str(r['id']):r for r in rows if r['status']=='pending'}
    if {r['id'] for r in rows}!=set(range(len(rows))):
        raise ValueError('Incomplete offered ledger')
    if not pending:
        return
    stats = ET.parse(folder/'stats.xml')
    if (int(stats.find('teleports').get('total')) or int(stats.find('safety').get('collisions'))
            or float(stats.find('performance').get('end'))!=end):
        raise ValueError('Invalid simulation or truncated horizon')
    for _,t in ET.iterparse(folder/'trips.xml'):
        if t.tag!='tripinfo':
            continue
        r = pending.pop(t.get('id'),None)
        a,b = float(t.get('depart')),float(t.get('arrival'))
        if (r is None or not math.isfinite(a) or not math.isfinite(b)
                or (t.get('vaporized') and not (t.get('vaporized')=='end' and b==-1))
                or (a!=-1 and not r['scheduled']<=a<end)
                or (b!=-1 and not 0<=a<=b<=end)):
            raise ValueError('Invalid, removed or duplicate trip')
        r.update(depart=a,arrival=b,status='arrived' if b>=0 else
                 'not_inserted' if a<0 else 'unfinished')
        t.clear()
    if pending:
        raise ValueError('Missing SUMO outcomes')


def summarize(rows):
    counts = Counter(r['status'] for r in rows)
    if set(counts)-{'unsnappable','no_path','coincident','arrived','unfinished','not_inserted'}:
        raise ValueError('Incomplete outcomes')
    n = len(rows)
    elapsed = []
    backlog = routed = cleared = 0
    normalized_at = 3600 + .09*max((r['distance'] for r in rows),default=0)
    for r in rows:
        t = math.inf
        if r['status']=='arrived':
            t = r['arrival']-r['scheduled']+.72*(r['walk_start']+r['walk_end'])
            elapsed.append(t)
        if r['status'] in ('arrived','unfinished','not_inserted'):
            routed += 1
            backlog += int(r['arrival']<0 or r['arrival']>BACKLOG_AT)
            cleared += int(0<=r['arrival']<=normalized_at)
        r['seconds'] = t if math.isfinite(t) else ''
        for c in CUTOFFS:
            r[f'u{c}'] = utility(r['distance'],t,c)
    sums = {str(c):math.fsum(r[f'u{c}'] for r in rows) for c in CUTOFFS}
    d = math.fsum(r['distance'] for r in rows)
    return dict(offered=n,counts=dict(counts),utilities=sums,
                points=sums['4']/n if n else None,
                coverage=1-counts['unsnappable']/n if n else None,
                routed=routed,conditional_service=sums['4']/routed if routed else None,
                distance_weighted=math.fsum(r['distance']*r['u4'] for r in rows)/d if d else None,
                arrival_seconds_p50_p90=np.percentile(elapsed,[50,90]).tolist() if elapsed else None,
                backlog_4200=backlog,backlog_share=backlog/routed if routed else None,
                normalized_at=normalized_at,cleared_share=cleared/routed if routed else None,
                late_arrivals=sum(int(r['status']=='arrived' and r['u4']==0) for r in rows))


def integrate(results, seeds, workloads=tuple(BANDS), cutoff=4):
    """Pool by offered exposure within cells. Equal policy and workload weights."""
    seeds = tuple(seeds)
    if (not seeds or len(set(seeds))!=len(seeds) or cutoff not in CUTOFFS
            or tuple(workloads) not in (tuple(BANDS),tuple(BANDS)[:3])):
        raise ValueError('Invalid panel')
    expected = set(product(DENSITIES,workloads,POLICIES,seeds))
    cells = defaultdict(list)
    identity = None
    for r in results:
        key = (r['density'],r['workload'],r['policy'],r['seed'])
        if key not in expected or r['coverage_status']=='unknown' or r['mode']!='density':
            raise ValueError('Unsupported, unexpected or duplicate cell')
        expected.remove(key)
        current = (r['protocol'],r['graph'],r['domain'],r['radius'],r['absolute'])
        if identity is not None and current!=identity:
            raise ValueError('Mixed score definitions or drawings')
        identity = current
        cells[key[:3]].append(r)
    if expected:
        raise ValueError('Incomplete panel')
    scores = {}
    for key,group in cells.items():
        n = sum(r['offered'] for r in group)
        if not n:
            raise ValueError('Zero exposure in condition')
        scores[key] = math.fsum(r['utilities'][str(cutoff)] for r in group)/n
    def mean(d,ws,ps):
        return math.fsum(scores[d,w,p] for w,p in product(ws,ps))/(len(ws)*len(ps))
    def auc(ws,ps):
        return math.fsum(weight*mean(d,ws,ps) for d,weight in zip(DENSITIES,(1,2,2,1)))/6
    return dict(estimate=auc(workloads,POLICIES),curve=[mean(d,workloads,POLICIES) for d in DENSITIES],
                by_policy={p:auc(workloads,[p]) for p in POLICIES},
                by_workload={w:auc([w],POLICIES) for w in workloads},
                cutoff=cutoff,banks=len(seeds),precision_certified=False)
