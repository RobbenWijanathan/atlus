from collections import Counter
import shutil
import networkx as nx
import pytest

from atlus.simulation.r4_3d_design import registry,slots,restore,skeleton,EDITS
from atlus.simulation.r4_3d_run import jobs,location,complete
from atlus.simulation.r4_3d_release import check_splits,validate,repeats,eligible_pairs
from atlus.simulation.r4_3d_queue import publish


def test_progress_recovers_from_locked_reader(tmp_path,monkeypatch):
    path = tmp_path/'status.json'
    original = type(path).replace
    calls = []
    def locked_once(self,out):
        calls.append(out)
        if len(calls)==1:
            raise PermissionError('file in use')
        return original(self,out)
    monkeypatch.setattr(type(path),'replace',locked_once)
    assert publish(path,dict(total=204))
    assert calls==[path,path] and '204' in path.read_text()


def test_review_is_not_a_learning_example():
    row = dict(group=1,parent='a',child='b',category='train',split='train',edit='removal')
    assert eligible_pairs([row,dict(row,category='review')],'train')==[dict(group=1,parent='a',child='b')]
    with pytest.raises(ValueError):
        eligible_pairs([dict(row,edit='disconnect')],'train')
    with pytest.raises(ValueError):
        eligible_pairs([dict(row,split='validation')],'train')
from atlus.simulation.r4_3c_rotation import turn


def test_design_and_split():
    rows = registry()
    check_splits(rows)
    assert len(list(slots()))==len(rows)==204
    assert Counter(x['split'] for x in rows)==dict(train=144,validation=48,stress=12)
    assert sum(len(list(jobs(x)))*2 for x in rows)==2400
    for e in EDITS:
        assert len({x['redundancy'] for x in rows if x['edit']==e})==4
    with pytest.raises(ValueError):
        check_splits([rows[0],dict(rows[1],child_topology=rows[0]['parent_topology'])])


@pytest.mark.parametrize('kind',(*EDITS,'disconnect'))
def test_edits(kind):
    r = next(x for x in registry() if x['edit']==kind)
    pairs = restore(r)
    a,b = (s.graph for s in pairs[0])
    assert a.nodes==b.nodes and a.frame==b.frame
    assert skeleton(a)==skeleton(turn(a,1))==r['parent_topology']
    assert len(b.arcs)-len(a.arcs)==dict(removal=-2,addition=2,reversal=0,crossing=2,disconnect=-2)[kind]
    h = nx.DiGraph((t.u,t.v) for t in b.arcs)
    if kind=='disconnect':
        assert nx.number_weakly_connected_components(h)==2
        assert len(pairs)==1
    else:
        assert nx.is_strongly_connected(h)
        assert pairs[1][0].rule==r['alternative']
    if kind=='crossing':
        mid = sorted(x for x,y in a.nodes)[r['side']*(r['side']//2)]
        def count(g):
            return sum((g.nodes[t.u][0]<mid)!=(g.nodes[t.v][0]<mid) for t in g.roads)
        assert (count(a),count(b))==(1,2)


def test_paired_repeats_and_tamper(tmp_path):
    row = registry()[0]
    folder = location(row)
    if not (folder/'verified.json').exists():
        pytest.skip('Requires first local pair')
    cases,pairs,_ = validate(row,folder)
    labels = {x['key']:x for x in cases}
    assert len(cases)==12 and len(pairs)==6
    assert len(repeats(pairs,labels))==2
    assert not complete(row,tmp_path)
    shutil.copytree(folder,tmp_path/'copy')
    dest = tmp_path/'copy'
    assert complete(row,dest)
    (dest/'cases.csv').write_bytes(b'corrupt')
    assert not complete(row,dest)
    with pytest.raises(ValueError):
        validate(row,dest)
