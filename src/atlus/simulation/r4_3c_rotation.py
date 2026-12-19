"""Separate coordinate-frame changes from physical redraws and compare mapped signal programs."""
from tempfile import TemporaryDirectory

from .graph_v2 import Frame, Link, Drawing, compile_graph
from .r4_3c_controls import (MAPS,generate,settings,graph,signatures,signal_ids,convert,table,REPORT)
from .r4_p3_controls import policy,check_inheritance


def quarter(pt,turns):
    x,y = pt
    return ((x,y),(-y,x),(-x,-y),(y,-x))[turns%4]


def turn(g,k,frame=False):
    links = tuple(Link(str(a.u),str(a.v),tuple(quarter(pt,k) for pt in line),
                       g.roads[a.road].access,level)
                  for a,(level,line) in zip(g.arcs,signatures(g)))
    legal = set(g.movements)
    bans = tuple((u,v) for u,a in enumerate(g.arcs) for v in g.outgoing[a.v] if (u,v) not in legal)
    names = tuple(str(i) for i in range(len(g.nodes)))
    nodes = tuple(zip(names,(quarter(pt,k) for pt in g.nodes)))
    return compile_graph(Drawing(links,nodes,names,bans),
                         Frame(angle_deg=90*k if frame else 0,half_m=g.frame.half_m))


def align_parent(g):
    """Quarter-turn convention for an unoriented square canvas with generated demand.

    Return a representative and the transform to apply to ALL edits and coordinates.
    Keep an explicit survey/editor frame instead whenever one is provided.
    """
    return min(((turn(g,k),k) for k in range(4)),key=lambda pair:pair[0].digest)


def mapped(g,k):
    p = generate(g,'combined')
    def unrotate(pt):
        return tuple(round(v,3) for v in quarter(pt,-k))
    keys = [(level,tuple(map(unrotate,line))) for level,line in signatures(g)]
    arcs = dict(zip(keys,zip(p.priorities,p.speeds_kmh)))
    signals = {unrotate(g.nodes[v]) for v in signal_ids(p)}
    legal = {(keys[a],keys[b]) for (a,b),ok in zip(g.movements,p.movement_mask) if ok}
    with TemporaryDirectory() as tmp:
        _,phases = convert(g,p,tmp)
    program = {(keys[int(a[1:])],keys[int(b[1:])]):s for (a,b),s in phases.items()}
    return arcs,signals,legal,program


def main():
    rows = []
    for name in MAPS:
        g = graph(name)
        a,s,m,p = mapped(g,0)
        canonical,_ = align_parent(g)
        for k in (1,2,3):
            fixed = turn(g,k,True)
            if fixed.digest!=g.digest or settings(generate(fixed,'combined'))!=settings(generate(g,'combined')):
                raise ValueError(('Coordinate frame drift',name,k))
            raw = turn(g,k)
            aligned,_ = align_parent(raw)
            if aligned.digest!=canonical.digest or settings(generate(aligned,'combined'))!=settings(generate(canonical,'combined')):
                raise ValueError(('Unoriented drawing drift',name,k))
            b,t,n,q = mapped(raw,k)
            if a.keys()!=b.keys():
                raise ValueError('Road identity drift')
            common = p.keys()&q.keys()
            rows.append(dict(name=name,degrees=k*90,frame_match=True,canonical_match=True,
                             link_changes=sum(a[i]!=b[i] for i in a),light_difference=len(s^t),
                             legal_difference=len(m^n),matched_turns=len(common),
                             phase_changes=sum(p[i]!=q[i] for i in common)))
    for name,rule in [('infill','keep_flat'),('removal','keep_flat'),('removal','keep_hierarchy')]:
        with TemporaryDirectory() as tmp:
            _,phases = convert(graph(name),policy(name,rule),tmp)
            print(name,rule,check_inheritance(name,rule,phases))
    table(REPORT/'r4_3c_rotation.csv',rows)


if __name__=='__main__':
    main()
