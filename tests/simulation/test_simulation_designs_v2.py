"""Synthetic parent assignment, edit identity and actual routing support."""
from collections import Counter
import json
import numpy as np
import pytest

from atlus.simulation.designs_v2 import (schedule, generate, materialize, validate_geometry,
                                         DEV, RESERVED)
from atlus.simulation.graph_v2 import compile_graph
from atlus.simulation.demand_v2 import requests
from atlus.simulation.policy_v2 import realize
from atlus.simulation.routing_v2 import assign


def test_assignment():
    plans = list(schedule())
    assert len({p['seed'] for p in plans})==len({p['parent'] for p in plans})==72
    assert Counter(p['role'] for p in plans)=={'development':48,'reserved':24}
    assert set(DEV).isdisjoint(RESERVED)
    assert {p['family'] for p in plans if p['role']=='reserved'}==set(RESERVED)
    assert set(Counter((p['family'],p['size'],p['redundancy']) for p in plans).values())=={2}
    with pytest.raises(ValueError,match='crossing'):
        validate_geometry([[(0,0),(200,200)],[(0,200),(200,0)]])


@pytest.mark.parametrize('family',DEV+RESERVED)
def test_parent_and_independent_edits(family):
    spec = next(s for s in schedule() if s['family']==family)
    record,edits = generate(spec)
    assert generate(spec)==(record,edits)
    stored = json.loads(json.dumps(record))
    graphs = {edit:compile_graph(materialize(stored,edit)) for edit in edits}
    assert len(set(g.digest for g in graphs.values()))==5
    g = graphs['parent']
    assert all(h.nodes==g.nodes and h.frame==g.frame for h in graphs.values())
    def arcs(h):
        return {(a.u,a.v) for a in h.arcs}
    original = arcs(g)
    assert arcs(graphs['shortcut'])>original and len(arcs(graphs['shortcut']))==len(original)+2
    assert arcs(graphs['removal'])<original and len(arcs(graphs['removal']))==len(original)-2
    diff = original.symmetric_difference(arcs(graphs['reversal']))
    assert len(diff)==2 and diff=={(v,u) for u,v in diff}
    assert arcs(graphs['length'])==original
    before = {(r.u,r.v):r.length for r in g.roads}
    increments = [r.length-before[r.u,r.v] for r in graphs['length'].roads]
    assert np.count_nonzero(increments)==1 and max(increments)>0
    if family in DEV:
        bank = requests(g,'inbound',spec['seed'],maximum=24)
        ledger = assign(g,realize(g,'PFA').movement_mask,bank)
        assert len(ledger.routes)==24 and all(r is not None for r in ledger.routes)
