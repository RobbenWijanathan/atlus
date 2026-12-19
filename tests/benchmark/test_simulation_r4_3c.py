from dataclasses import replace
from itertools import combinations
from math import dist

import pytest

from atlus.simulation.r4_3c import design,SEEDS
from atlus.simulation.r4_3c_controls import (MAPS,EDITS,RULES,case,graph,generate,signal_ids,
                                           signatures,settings,preserve)
from atlus.simulation.r4_3c_rotation import turn,align_parent
from atlus.simulation.r4_3c_audit import route_check
from atlus.simulation.r4_3c_analysis import reroutes,summarize,comparisons, METRICS
from atlus.simulation.r4_3c_guard import guarded,protect,reachable,infrastructure
from atlus.simulation.r4_3c_corrected import corrected
from atlus.simulation.r4_infrastructure import scenarios,edit_scenario,compile_scenario


def test_panel_identity():
    rows = design()
    unique = {r['key']:r for r in rows}
    assert len(rows)==1440 and len(unique)==1344
    assert sum(r['purpose']=='3b' for r in unique.values())==320
    idx = {(r['name'],r['rule'],r['workload'],r['offered'],r['seed']) for r in rows}
    assert len(idx)==len(rows)
    for w,_,_,n,a,b in comparisons():
        for s in SEEDS:
            assert (*a,w,n,s) in idx and (*b,w,n,s) in idx


@pytest.mark.parametrize('name',MAPS)
def test_policy_isolation(name):
    g = graph(name)
    p = {rule:generate(g,rule) for rule in RULES}
    for rule,field in [('equal','priorities'),('PHA','speeds'),('PFR','mask'),('TFA','junctions')]:
        a,b = settings(p[rule]),settings(p['PFA'])
        a.pop(field)
        b.pop(field)
        assert a==b
    assert replace(p['short'],cycle=90,code='SFA')==p['spaced']
    assert signal_ids(p['spaced'])==signal_ids(p['combined'])
    assert all(dist(g.nodes[i],g.nodes[j])>=450 for i,j in combinations(signal_ids(p['combined']),2))
    assert p['PFR'].movement_mask==p['combined'].movement_mask
    allowed = {i for (i,j),ok in zip(g.movements,p['PFR'].movement_mask) if ok}
    assert allowed=={i for i,_ in g.movements}


@pytest.mark.parametrize('name',EDITS)
def test_preservation(name):
    original = graph(EDITS[name][0])
    prior = generate(original,'combined')
    child,p,changed = case(name,'keep')
    assert len(changed)==2
    origin = {k:i for i,k in enumerate(signatures(original))}
    for j,k in enumerate(signatures(child)):
        if k in origin:
            i = origin[k]
            assert (p.speeds_kmh[j],p.priorities[j])==(prior.speeds_kmh[i],prior.priorities[i])
    assert all(v in changed or x==prior.junctions[v] for v,x in enumerate(p.junctions))
    with pytest.raises(ValueError):
        preserve(original,child,prior,replace(p,cycle=60))


def test_structural_ban_survives():
    g = graph('base')
    a,b = next((i,j) for i,j in g.movements if g.arcs[i].road!=g.arcs[j].road)
    restricted = replace(g,movements=tuple(x for x in g.movements if x!=(a,b)),digest='restricted')
    data = f'<routes><vehicle><route edges="e{a} e{b}"/></vehicle></routes>'
    for rule in RULES:
        with pytest.raises(ValueError,match='Illegal'):
            route_check(data,restricted,infrastructure(restricted,rule))


@pytest.mark.parametrize('name',(*MAPS,*EDITS))
def test_guard_preserves_reachability(name):
    g,p,_ = guarded(name,'combined')
    assert reachable(g,p)==reachable(g,generate(g,'PFA'))
    assert protect(g,p)==p
    if name in EDITS:
        _,keep,changed = guarded(name,'keep')
        assert len(changed)==2 and reachable(g,keep)==reachable(g,p)


def test_guard_fails_closed_and_limits_reruns():
    g = graph('irregular2')
    with pytest.raises(ValueError,match='incompatible'):
        protect(g,generate(g,'combined'),set())
    rows = list(corrected())
    changes = {r['key'] for old,r in rows if old['key']!=r['key']}
    assert len(changes)==136
    for old,r in rows:
        assert (old['key']==r['key'])==(old['controls']==r['controls'])
        assert all(old[k]==r[k] for k in ('offered','seed','workload','graph','radius'))


def test_public_scenario_selection():
    grid = list(scenarios(graph('base')))
    assert [s.rule for s in grid]==['PFA','spaced','short']
    irregular = list(scenarios(graph('irregular2')))
    assert len(irregular)==len({s.key for s in irregular})==6
    assert next(s for s in irregular if s.rule=='combined').speed_classes==(30,50)
    for name in MAPS:
        for s in scenarios(graph(name),diagnostics=True):
            assert s.policy==guarded(name,s.rule)[1]


@pytest.mark.parametrize('name',EDITS)
def test_public_edit_matches_released_policy(name,tmp_path):
    parent = next(s for s in scenarios(graph(EDITS[name][0])) if s.rule=='combined')
    g,p,_ = guarded(name,'keep')
    child = edit_scenario(parent,g)
    assert child.policy==p
    assert edit_scenario(parent,g,regenerate=True).policy==guarded(name,'combined')[1]
    with pytest.raises(ValueError):
        compile_scenario(child,tmp_path)
    compile_scenario(child,tmp_path,parent=parent)


def test_unoriented_edit_uses_parent_frame():
    g = graph('irregular1')
    x = guarded('cut','keep')[0]
    keys = []
    for k in range(4):
        parent = next(s for s in scenarios(turn(g,k),unoriented_square=True) if s.rule=='combined')
        keys.append((parent.key,edit_scenario(parent,turn(x,k)).key))
    assert len(set(keys))==1


def test_reorientation_preserves_mask_and_program_inputs():
    g = graph('irregular2')
    a,_ = align_parent(g)
    for k in (1,2,3):
        b,_ = align_parent(turn(g,k))
        assert b.digest==a.digest
        assert settings(generate(b,'combined'))==settings(generate(a,'combined'))
        assert turn(g,k,True).digest==g.digest


def test_reroutes_and_balanced_comparison():
    assert reroutes({'a':'e2'},{'a':'e1','b':'e2'})==(1,1)
    with pytest.raises(ValueError):
        reroutes({'a':'e1'},{})
    pairs = [dict(workload='inbound',name=name,offered=n,test='contrast',seed=s,
                  alias=False,**{k:value for k in METRICS})
             for s in SEEDS for name,value,loads in [('a',4,(125,1000)),('b',-2,(125,))] for n in loads]
    _,_,results = summarize(pairs)
    assert results[0]['points']==1
    with pytest.raises(ValueError):
        summarize(pairs[1:])
