"""Additional structural diagnostics. No demand, traffic outcomes or confirmation drawings."""
from tempfile import TemporaryDirectory
from pathlib import Path
import networkx as nx

from .r4_3c_controls import MAPS,graph,generate,settings,signal_ids,digest,REPORT,table,convert
from .r4_layouts import build,transfer_panel
from .plan_inbound_v2 import read


def reachable(g,p):
    """Count ordered reachable arc pairs, including self, by SCC condensation."""
    h = nx.DiGraph()
    h.add_nodes_from(range(len(g.arcs)))
    h.add_edges_from(edge for edge,ok in zip(g.movements,p.movement_mask) if ok)
    c = nx.condensation(h)
    sizes = {v:len(c.nodes[v]['members']) for v in c}
    total = sum(n*(n+sum(sizes[t] for t in nx.descendants(c,v))) for v,n in sizes.items())
    return len(sizes),total


def inspect(name,g,compile_net):
    p = generate(g,'combined')
    scc0,total = reachable(g,generate(g,'spaced'))
    scc1,after = reachable(g,p)
    if after>total:
        raise ValueError('Added legal movement')
    warnings = []
    if compile_net:
        with TemporaryDirectory() as tmp:
            convert(g,p,tmp)
            warnings = [line for line in (Path(tmp)/'netconvert.log').read_text().splitlines()
                        if line.startswith('Warning:')]
    return dict(name=name,graph=g.digest,controls=digest(settings(p)),nodes=len(g.nodes),
                arcs=len(g.arcs),major=p.priorities.count(2),signals=len(signal_ids(p)),
                blocked=p.movement_mask.count(False),scc_before=scc0,scc_after=scc1,
                pairs_before=total,lost_pairs=total-after,compiled_here=compile_net,
                warnings=len(warnings),other_warnings=sum('turning radius' not in x for x in warnings),
                example=next((x for x in warnings if 'turning radius' not in x),''))


def main():
    expected = {r['group']:r['graph'] for r in read(REPORT/'r4_layouts.csv')
                if r['series']=='transfer_probe' and r['role']=='development'}
    rows = [inspect(name,graph(name),False) for name in MAPS]
    for d in transfer_panel():
        name = f'{d.family}-{d.side}-{d.seed}'
        g = build(d)
        if expected.pop(name)!=g.digest:
            raise ValueError('Probe identity')
        rows.append(inspect(name,g,True))
        print(name,rows[-1]['lost_pairs'],rows[-1]['warnings'],flush=True)
    if expected:
        raise ValueError('Missing development probes')
    table(REPORT/'r4_3c_scale.csv',rows)


if __name__=='__main__':
    main()
