import numpy as np
import pytest
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix
from atlus.simulation.scale_audit import directed, spatial
from atlus.simulation.graph_v2 import Drawing, Link, compile_graph
from atlus.simulation.scale_layouts import resize


@pytest.mark.parametrize("seed",range(6))
def test_directed_pairs_against_explicit_paths(seed):
    rng = np.random.default_rng(seed)
    a = rng.random((25,25)) < seed*.025
    core = rng.random(25) < .6
    d = shortest_path(csr_matrix(a),directed=True)[core][:,core]
    assert directed(25,np.argwhere(a),core)[-1] == np.isfinite(d).sum()-core.sum()


def test_central_route_leaves_frame_without_outside_junction():
    road = Link('a','b',((-200.,0.),(0.,5300.),(200.,0.)))
    g = compile_graph(Drawing((road,)))
    state = spatial(g)
    assert state['core_pairs']==2 and state['reachable']==1
    assert state['inside_reachable']==0 and state['buffer_gain_pp']==50


def test_physical_resize_preserves_direction():
    d = Drawing((Link('a','b',((0,0),(30,40))),),nodes=(('z',(111,111)),))
    x = resize(d,2)
    assert x.nodes==(('z',(222.,222.)),)
    assert x.links[0].u=='a' and x.links[0].v=='b'
    assert compile_graph(x).arcs[0].length==100
    assert compile_graph(d).arcs[0].length==50
    with pytest.raises(ValueError):
        resize(d,0)


def test_metro_weighted_blend():
    pytest.importorskip('torch')
    from atlus.simulation.scale_blend import compare
    a=np.array([2.,2.,0.])
    b=np.array([0.,0.,2.])
    out=compare(a,b,['a','a','b'])
    assert out['oracle_neural_weight']==.5
    assert out['tree']==pytest.approx(np.sqrt(2))
    assert out['equal_mix']==1
    assert compare(a,a,['a','a','b'])['oracle_neural_weight']==0
