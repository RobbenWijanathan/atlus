from collections import Counter
from dataclasses import asdict
from statistics import stdev

import pytest

from atlus.simulation.r4_3e import EDITS, jobs, pair, slots, skeleton
from atlus.simulation.r4_3e_release import check_direction_sets, directions, effects
from atlus.simulation.r4_3e_streets import detour, direction
from atlus.simulation.r4_3e_analysis import disagreement


def test_registered_counts_and_splits():
    rows = list(slots())
    assert len(rows)==96 and Counter(x['split'] for x in rows)=={'train':72,'validation':24}
    assert sum(2*n for x in rows for n,_ in jobs(x))==1560000
    assert len({s for x in rows for n,s in jobs(x)})==96
    for base in range(24):
        block = [r for r in rows if r['base']==base]
        assert len({(x['km'],x['share']) for x in block})==4
        assert len({(x['split'],tuple(jobs(x)),x['seed'],x['edit']) for x in block})==1


@pytest.mark.parametrize('edit',EDITS)
def test_direction_nested_and_edit_matched(edit):
    r = dict(next(slots()),edit=edit,family='organic',side=14)
    a,b,e = pair(r)
    c,d,f = pair(dict(r,share=.3))
    assert e==f
    for low,high in [(a,c),(b,d)]:
        assert skeleton(low)==skeleton(high) and low.nodes==high.nodes
        check_direction_sets(directions(asdict(low)),directions(asdict(high)))
    for before,after in [(a,b),(c,d)]:
        u,v = (directions(asdict(g)) for g in (before,after))
        assert len(u^v)==2
        if edit=='reversal':
            assert len(u)==len(v) and (next(iter(u-v))[::-1] in v-u)
        elif edit=='removal':
            assert v<u
        else:
            assert u<v


def test_refuse_direction_drift():
    for bad in [{(1,0),(1,2)},{(0,1)}]:
        with pytest.raises(ValueError):
            check_direction_sets({(0,1),(1,2),(2,1)},bad)


def test_uncertainty_uses_paired_repeats():
    values = [-2,0,2,4]
    row = effects(values)
    assert row['opposite']==1 and row['delta']==1 and row['se']==stdev(values)/2
    for bad in [values[:3],[1,2,3,float('nan')]]:
        with pytest.raises(ValueError):
            effects(bad)
    one,two = disagreement([-1,-1,1,1])
    assert one['sign_flip']==2/3 and two['sign_flip']==1/3 and two['ties']==2/3


def test_tag_and_anchor_diagnostics():
    assert direction({'oneway':'-1'})=='reverse'
    assert direction({'oneway':'no','highway':'motorway'})=='both'
    assert direction({'highway':'motorway'})=='inferred'
    assert direction({'oneway':'alternating'})=='unknown'
    assert direction({'highway':'residential'})=='default'
    result = detour([(-750.,0.),(750.,0.)],[(0,1,1800.),(0,1,2100.)],2.)
    assert result['reachable']==.5 and result['detour']==1.2
