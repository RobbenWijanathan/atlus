"""Protect the drawing's structural reachability when assigning synthetic reversal bans."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx

from .r4_3c_controls import (generate,case,EDITS,MAPS,graph,preserve,settings,digest,
                             REPORT,convert,phase_keys,table)
from .r4_3c_scale import reachable,build,transfer_panel,read


def protect(g,p,mutable=None):
    """Only restore generator-removed reversals. Build a path witness for each omitted turn."""
    if (p.graph_hash!=g.digest or len(p.movement_mask)!=len(g.movements)
            or any(not ok and allowed for ok,allowed in zip(p.movement_mask,p.layout.restricted))):
        raise ValueError('Expected the generated reversal policy')
    mask = list(p.movement_mask)
    h = nx.DiGraph()
    h.add_nodes_from(range(len(g.arcs)))
    h.add_edges_from(pair for pair,ok in zip(g.movements,mask) if ok)
    c = nx.condensation(h)
    labels = c.graph['mapping']
    missing = []
    for k,(i,j) in enumerate(g.movements):
        if mask[k] or labels[i]==labels[j]:
            continue
        a,b = labels[i],labels[j]
        if mutable is not None and g.arcs[i].v not in mutable:
            missing.append((a,b))
        elif not nx.has_path(c,a,b):
            mask[k] = True
            c.add_edge(a,b)
    if any(not nx.has_path(c,a,b) for a,b in missing):
        raise ValueError('Preservation incompatible with structural reachability')
    return replace(p,movement_mask=tuple(mask))


def infrastructure(g,rule):
    p = generate(g,rule)
    return protect(g,p) if rule in ('combined','PFR') else p


@lru_cache(None)
def guarded(name,rule):
    g,_,_ = case(name,rule)
    if rule!='keep':
        return g,infrastructure(g,rule),set()
    parent = graph(EDITS[name][0])
    p,changed = preserve(parent,g,infrastructure(parent,'combined'),generate(g,'combined'))
    return g,protect(g,p,changed),changed


def main():
    previous = {r['name']:r for r in read(REPORT/'r4_3c_scale.csv')}
    rows = []
    programs = {}
    def check(name,g,p,changed):
        prior = previous.get(name)
        if prior is not None and prior['graph']!=g.digest:
            raise ValueError('Geometry drift')
        _,total = reachable(g,generate(g,'spaced'))
        _,after = reachable(g,p)
        if after!=total:
            raise ValueError('Lost reachability')
        with TemporaryDirectory() as tmp:
            info,phases = convert(g,p,tmp)
            warnings = [line for line in (Path(tmp)/'netconvert.log').read_text().splitlines()
                        if line.startswith('Warning:')]
            if any('turning radius' not in line for line in warnings):
                raise ValueError(warnings[:2])
        programs[name] = phase_keys(g,phases)
        count = 0
        if changed:
            def stable(src):
                return {k:v for k,v in src.items() if k[0] not in {g.nodes[i] for i in changed}}
            old = stable(programs[EDITS[name][0]])
            if stable(programs[name])!=old:
                raise ValueError('Changed program')
            count = len(old)
        rows.append(dict(name=name,rule='keep' if changed else 'combined',graph=g.digest,
                         controls=digest(settings(p)),arcs=len(g.arcs),verified=count,
                         restored=p.layout.restricted.count(False)-p.movement_mask.count(False),
                         blocked=p.movement_mask.count(False),lost_pairs=total-after,warnings=info['warnings']))
    for name in (*MAPS,*EDITS):
        check(name,*guarded(name,'combined'))
        if name in EDITS:
            check(name,*guarded(name,'keep'))
    for d in transfer_panel():
        name = f'{d.family}-{d.side}-{d.seed}'
        g = build(d)
        check(name,g,infrastructure(g,'combined'),set())
        print(name,rows[-1]['restored'],flush=True)
    if set(previous)-{r['name'] for r in rows}:
        raise ValueError('Missing probe')
    table(REPORT/'r4_3c_guard.csv',rows)


if __name__=='__main__':
    main()
