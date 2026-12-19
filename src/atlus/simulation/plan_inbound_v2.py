"""Prospective v2 design only. No simulator, training jobs or outcome-based assignments.

Run from atlus-surrogate with python -m atlus.simulation.plan_inbound_v2.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import csv
import io
import json

REPORT = Path('dataset/reports/mobility_data_pilot')
SPLIT = REPORT / 'ann_split_v1.csv'
LOADS = (1000, 2000, 3000, 4000)
POLICIES = tuple(''.join(x) for x in product('PS', 'FH', 'AR'))
VERSION = 'atlus-inbound-v2-design1'


def token(*parts):
    return sha256(json.dumps((VERSION, *parts), separators=(',', ':')).encode()).hexdigest()


def seed(*parts):
    # 31-bit positive seeds, excluding the v1 range.
    return 100000 + int(token(*parts)[:16], 16) % 2000000000


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def select(rows):
    if len(rows) != 342 or len({r['city_id'] for r in rows}) != 342:
        raise ValueError('Catalog mismatch')
    if len({r['group'] for r in rows}) != 329 or len({
        (r['group'], r['role'], r['outer_fold'], r['acquisition_order']) for r in rows
    }) != 329:
        raise ValueError('Inconsistent parent roles')
    eligible = [r for r in rows if r['role'] == 'development' and
                1 <= int(r['acquisition_order']) <= 96]
    orders = {int(r['acquisition_order']) for r in eligible}
    if (len(eligible) != 102 or len({r['group'] for r in eligible}) != 96 or
            orders != set(range(1, 97)) or any(
                r['static_support'] != 'True' or r['original_split'] != 'development' or
                int(r['outer_fold']) != (int(r['acquisition_order']) - 1) % 5 + 1
                for r in eligible)):
        raise ValueError('Unexpected development block')
    return sorted(eligible, key=lambda r: (int(r['acquisition_order']), r['city_id']))


def design(rows):
    maps = select(rows)
    panel = set()
    for offset in (0, 48):
        block = [r for r in maps if offset < int(r['acquisition_order']) <= offset + 48]
        groups = sorted({r['group'] for r in block}, key=lambda g: token('panel', g))
        for group in groups[:12]:
            panel.add(min((r['city_id'] for r in block if r['group'] == group),
                          key=lambda c: token('panel_map', c)))
    for r in maps:
        city, group = r['city_id'], r['group']
        for bank in (1, 2):
            for q in (LOADS if bank == 1 else (4000,)):
                for policy in (*POLICIES, 'LFA') if q == 4000 else POLICIES:
                    extra = city in panel and q == 4000 and policy != 'LFA'
                    for engine in range(1, 3 if extra else 2):
                        yield dict(city_id=city, group=group, fold=int(r['outer_fold']),
                                   acquisition_order=int(r['acquisition_order']),
                                   panel=int(city in panel), policy=policy, load=q,
                                   bank=bank, engine=engine,
                                   request_seed=seed('request', group, bank),
                                   driver_seed=seed('driver', group, bank, engine),
                                   probe_seed=seed('probe', group))


def verify(plan):
    streams, cells = {}, set()
    for r in plan:
        key = tuple(r[k] for k in ('city_id', 'policy', 'load', 'bank', 'engine'))
        if key in cells:
            raise ValueError('Duplicate cell')
        cells.add(key)
        for field, suffix in [('request_seed', (r['bank'],)),
                              ('driver_seed', (r['bank'], r['engine'])), ('probe_seed', ())]:
            identity = (field, r['group'], *suffix)
            if streams.setdefault(r[field], identity) != identity:
                raise ValueError('Stream collision')
    if Counter(r['load'] for r in plan) != {1000:816, 2000:816, 3000:816, 4000:2220}:
        raise ValueError('Incomplete matrix')


def budget(counts):
    # Interpolation and high-load scenarios are planning assumptions.
    old = read(REPORT / 'ann_block_01_runs.csv')
    if Counter(int(r['load']) for r in old) != {1000:510, 4000:510}:
        raise ValueError('Historical timing mismatch')
    low, high = (sum(float(r['seconds']) for r in old if int(r['load']) == n) / 510
                 for n in (1000, 4000))
    scale = 127.93534283638 / 60 / (510 * (low + high))
    return [round(scale * sum(n * (low + (high - low) * ((q-1000)/3000)**power)
                              for q, n in counts.items()), 2) for power in (2, 1, .5)]


def main():
    if sha256(SPLIT.read_bytes()).hexdigest() != (
            "2ca58a36f1bbb8328db5f8f26cfda17dbfaf09c8067c5474a45753452f7eebe2"):
        raise ValueError("Frozen split changed")
    rows = read(SPLIT)
    plan = list(design(rows))
    verify(plan)
    path = REPORT / 'ann_inbound_v2_plan.csv'
    with io.StringIO(newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(plan[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(plan)
        payload = f.getvalue().encode('utf8')
    if path.exists() and path.read_bytes() != payload:
        raise ValueError('Existing plan differs. Version any new design separately.')
    if not path.exists():
        path.write_bytes(payload)
    print('Plan only', len(plan), 'runs', sum(r['load'] for r in plan), 'requests')
    print('Split SHA256', sha256(SPLIT.read_bytes()).hexdigest())
    print('Plan SHA256', sha256(path.read_bytes()).hexdigest())
    print('Hours', budget(Counter(r['load'] for r in plan)))


if __name__ == '__main__':
    main()
