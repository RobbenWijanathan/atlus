"""Conditional infrastructure and parent-preserving edits on metric directed drawings."""
from dataclasses import replace
from functools import lru_cache
from math import dist
from tempfile import TemporaryDirectory

from .ann_v2_r3_edits import signatures,rank,connectivity,preserves,modified
from .policy_v2 import realize
from .r4_p3_controls import graph,signal_ids,place,select,convert,phase_keys,REPORT,table,WIDTH
from .r4_simulation import digest

MAPS = ('base','infill','growth','irregular1','irregular2','branch')
EDITS = {'cut':('irregular1','removal'),'reverse':('irregular2','reversal')}
RULES = ('PFA','equal','PHA','PFR','TFA','spaced','short','combined')


def generate(g,rule):
    if rule not in RULES:
        raise ValueError('Unknown control rule')
    p = realize(g,dict(equal='PFA',spaced='SFA',short='S60',combined='SHR').get(rule,rule))
    if rule=='equal':
        p = replace(p,priorities=(1,)*len(g.arcs))
    if rule in ('spaced','short','combined'):
        p = place(p,select(g,signal_ids(p),450.))
    return p


def settings(p):
    return dict(junctions=p.junctions,priorities=p.priorities,speeds=p.speeds_kmh,
                mask=p.movement_mask,cycle=p.cycle if signal_ids(p) else None)


def preserve(parent,child,old,fresh):
    """Match exact directed polylines in the same metric coordinates. Reject node changes."""
    if (parent.nodes!=child.nodes or old.graph_hash!=parent.digest or
            fresh.graph_hash!=child.digest or old.cycle!=fresh.cycle):
        raise ValueError('Incompatible edit reference')
    before,after = signatures(parent),signatures(child)
    if len(set(before))!=len(before) or len(set(after))!=len(after):
        raise ValueError('Ambiguous directed geometry')
    lookup = {key:i for i,key in enumerate(before)}
    origin = [lookup.get(k) for k in after]
    changed = set()
    common = set(before)&set(after)
    for g,keys in ((parent,before),(child,after)):
        for a,k in zip(g.arcs,keys):
            if k not in common:
                changed.update((a.u,a.v))
    legal = {(before[a],before[b]) for a,b in parent.movements}
    now = {(after[a],after[b]) for a,b in child.movements}
    junction = {k:a.v for g,keys in ((parent,before),(child,after)) for k,a in zip(keys,g.arcs)}
    changed.update(junction[a] for a,b in legal^now)
    def shared(x,y):
        return tuple(y[j] if i is None else x[i] for j,i in enumerate(origin))
    prior = dict(zip(parent.movements,old.movement_mask))
    mask = tuple(fresh.movement_mask[k] if child.arcs[i].v in changed else prior[origin[i],origin[j]]
                 for k,(i,j) in enumerate(child.movements))
    nodes = list(fresh.junctions)
    for v in range(len(nodes)):
        if v not in changed:
            nodes[v] = old.junctions[v]
    # An unchanged light takes precedence over a proposed new light in its spacing radius.
    kept = signal_ids(old)-changed
    for v in changed:
        if nodes[v]=='traffic_light' and any(dist(child.nodes[v],child.nodes[u])<450 for u in kept):
            nodes[v] = 'priority'
    lights = frozenset(i for i,t in enumerate(nodes) if t=='traffic_light')
    return replace(fresh,junctions=tuple(nodes),layout=replace(fresh.layout,signals=lights),
                   priorities=shared(old.priorities,fresh.priorities),
                   speeds_kmh=shared(old.speeds_kmh,fresh.speeds_kmh),movement_mask=mask),changed


@lru_cache(None)
def edit(name):
    parent,kind = EDITS[name]
    g = graph(parent)
    if len(g.movements)!=sum(len(g.outgoing[a.v]) for a in g.arcs):
        raise ValueError('Explicit bans require an edited drawing with bans carried forward')
    lights = signal_ids(generate(g,'combined'))
    prior = connectivity(g)
    def order(i):
        r = g.roads[i]
        return (-len(lights&{r.u,r.v}),rank('3c',name,i))
    for i in sorted(range(len(g.roads)),key=order):
        if len(g.roads[i].arcs)!=(2 if kind=='removal' else 1) or not preserves(prior,connectivity(g,i,kind)):
            continue
        child = modified(g,i,kind)
        removed = {signatures(g)[j] for j in g.roads[i].arcs}
        expected = set(signatures(g))-removed
        if kind=='reversal':
            expected.update((l,line[::-1]) for l,line in removed)
        if child.nodes!=g.nodes or set(signatures(child))!=expected:
            raise ValueError('Secondary changes')
        return child,i
    raise ValueError('No eligible edit')


@lru_cache(None)
def case(name,rule):
    if name not in EDITS:
        g = graph(name)
        return g,generate(g,rule),set()
    g,_ = edit(name)
    if rule=='combined':
        return g,generate(g,rule),set()
    if rule!='keep':
        raise ValueError('Unknown edit')
    parent = graph(EDITS[name][0])
    p,changed = preserve(parent,g,generate(parent,'combined'),generate(g,'combined'))
    if len(changed)!=2:
        raise ValueError('Unexpected affected junctions')
    return g,p,changed


def inventory():
    rows = []
    programs = {}
    for name in (*MAPS,*EDITS):
        for rule in (('combined','keep') if name in EDITS else RULES):
            g,p,changed = case(name,rule)
            with TemporaryDirectory() as tmp:
                info,phases = convert(g,p,tmp)
            verified = 0
            programs[name,rule] = phase_keys(g,phases)
            if changed:
                def stable(src):
                    return {k:v for k,v in src.items() if k[0] not in {g.nodes[j] for j in changed}}
                before = stable(programs[EDITS[name][0],'combined'])
                if before!=stable(programs[name,rule]):
                    raise ValueError('Inherited movement timing changed')
                verified = len(before)
            lights = signal_ids(p)
            spacing = min((dist(g.nodes[i],g.nodes[j]) for i in lights for j in lights if i<j),default=None)
            if spacing is not None and spacing<450:
                raise ValueError('Signal conflict')
            rows.append(dict(name=name,rule=rule,graph=g.digest,controls=digest(settings(p)),
                       arcs=len(g.arcs),high_priority=p.priorities.count(2),fast=p.speeds_kmh.count(50),
                       slow=p.speeds_kmh.count(30),signals=len(lights),min_spacing=spacing,
                       stops=p.junctions.count('priority_stop'),cycle=p.cycle if lights else None,
                       blocked=p.movement_mask.count(False),road=edit(name)[1] if name in EDITS else None,
                       changed=len(changed),verified=verified,warnings=info['warnings']))
    table(REPORT/'r4_3c_controls.csv',rows)


if __name__=='__main__':
    inventory()
