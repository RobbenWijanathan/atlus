from collections import Counter, defaultdict
from hashlib import sha256

import pytest

from atlus.simulation.plan_inbound_v2 import (
    LOADS, POLICIES, REPORT, SPLIT, budget, design, read, verify
)


def test_plan_matches_frozen_roles_and_csv():
    rows = read(SPLIT)
    plan = list(design(rows))
    verify(plan)
    assert plan == list(design(rows[::-1]))
    assert read(REPORT/'ann_inbound_v2_plan.csv') == [
        {k: str(v) for k, v in r.items()} for r in plan]
    assert sha256(SPLIT.read_bytes()).hexdigest() == (
        '2ca58a36f1bbb8328db5f8f26cfda17dbfaf09c8067c5474a45753452f7eebe2')
    allowed = {r['city_id'] for r in rows if r['role']=='development'
               and int(r['acquisition_order'])<=96}
    assert {r['city_id'] for r in plan} == allowed
    assert len(allowed)==102 and len({r['group'] for r in plan})==96
    assert len(plan)==4668 and sum(r['load'] for r in plan)==13776000
    assert budget(Counter(r['load'] for r in plan))==[10.93,12.17,13.28]


def test_fully_crossed_and_paired():
    plan = list(design(read(SPLIT)))
    by_map = defaultdict(list)
    for r in plan:
        by_map[r['city_id']].append(r)
    panel = [rs[0] for rs in by_map.values() if rs[0]['panel']]
    assert len(panel)==len({r['group'] for r in panel})==24
    assert sum(r['acquisition_order']<=48 for r in panel)==12
    assert len(set(POLICIES))==8
    for rs in by_map.values():
        assert len(rs)==42+16*rs[0]['panel']
        assert len({r['probe_seed'] for r in rs})==1
        for bank in (1,2):
            cells = [r for r in rs if r['bank']==bank]
            assert len({r['request_seed'] for r in cells})==1
            for engine in (1,2):
                part = [r for r in cells if r['engine']==engine]
                if engine==2 and not rs[0]['panel']:
                    assert not part
                    continue
                assert len({r['driver_seed'] for r in part})==1
                expected = {(p,q) for p in POLICIES
                            for q in (LOADS if (bank,engine)==(1,1) else [4000])}
                if engine==1:
                    expected.add(('LFA',4000))
                assert {(r['policy'],r['load']) for r in part}==expected


def test_invalid_designs_rejected():
    rows = read(SPLIT)
    plan = list(design(rows))
    with pytest.raises(ValueError):
        verify(plan[:-1])
    with pytest.raises(ValueError):
        verify(plan+[plan[0]])
    with pytest.raises(ValueError):
        verify([dict(plan[0], driver_seed=plan[0]['request_seed'])]+plan[1:])
    next(r for r in rows if r['acquisition_order']=='1')['role']='confirmation'
    with pytest.raises(ValueError):
        list(design(rows))
