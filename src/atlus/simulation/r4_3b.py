"""Phase 3B. Reuse the unchanged simulator identity and verify each case on completion."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
from pathlib import Path
import json

from .r4_p3 import (WIDTH, CAL, ROOT, REPORT, version, digest, graph, effective, execute,
                    table, sha, dump)
from .r4_p3_data import verify

SEEDS = (49001,49002,49003,49004)
SQUARES = ('base','infill','stretch','growth')
PATTERNS = ('inbound','local','distributed','cross')
GRID = (125,1000,1250,1500,1750,2000)
OUT = ROOT/'verified_3b_v2'
PROTOCOL = REPORT/'r4_3b_protocol.md'


def schedule():
    for name in CAL:
        for rule in ('PFA','spaced','SFA') if name=='infill' else ('PFA','spaced'):
            extend = rule=='PFA' and name in (*SQUARES,'irregular2')
            yield name,rule,'inbound',GRID+((3000,4000) if extend else ())
    yield 'removal','keep_flat','inbound',GRID
    for name,workload in product(SQUARES,PATTERNS[1:]):
        yield name,'spaced',workload,(125,1000,2000,4000)


def design():
    rows = []
    for name,rule,workload,loads in schedule():
        for s,n in product(SEEDS,loads):
            attrs = dict(protocol=digest(version()),graph=graph(name).digest,km=WIDTH[name],
                         controls=digest(effective(name,rule)),workload=workload,seed=s,
                         offered=n,radius=500,coverage_status='closed')
            rows.append(dict(name=name,rule=rule,purpose='3b',key=digest(attrs),**attrs))
    if len({r['key'] for r in rows})!=len(rows):
        raise ValueError('Duplicate effective case')
    return rows


def verifier():
    return {k:sha(Path(__file__).with_name(k+'.py')) for k in ('r4_p3_data','r4_verify','r4_3b')}


def check(row):
    key = row['key']
    path = OUT/(key+'.json')
    if path.exists():
        old = json.loads(path.read_bytes())
        if (old['verifier']==verifier() and old['label']['key']==key
                and old['label']['archive_sha']==sha(ROOT/(key+'.zip'))):
            return
    execute(row)
    label = verify(row,4000)
    tmp = path.with_suffix('.partial')
    dump(tmp,dict(verifier=verifier(),label=label))
    tmp.replace(path)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows = design()
    table(REPORT/'r4_3b_plan.csv',rows)
    print(len(rows),sum(r['offered'] for r in rows),flush=True)
    failures = []
    with ProcessPoolExecutor(5) as pool:
        tasks = {pool.submit(check,r):r for r in sorted(rows,key=lambda r:-r['offered'])}
        for i,f in enumerate(as_completed(tasks),1):
            if f.exception():
                row = tasks[f]
                failures.append(row['key'])
                print(row['name'],row['workload'],row['offered'],repr(f.exception()),flush=True)
            if i%20==0:
                print(i,len(rows),len(failures),flush=True)
    if failures:
        raise RuntimeError(failures)


if __name__=='__main__':
    main()
