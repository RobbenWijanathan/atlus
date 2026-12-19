import math
import pytest
from atlus.simulation.graph_v2 import compile_graph, Drawing, Link, Frame


@pytest.mark.parametrize("split", [False, True])
def test_true_midpoint_retains_diagonal(split):
    a,b,c = (0.,0.), (50.0005,11.5), (100.001,23.)
    base = compile_graph(Drawing((Link('a','c',(a,c)),)))
    links = ((Link('a','b',(a,b)),Link('b','c',(b,c))) if split else
             (Link('a','c',(a,b,c)),))
    assert compile_graph(Drawing(links)) == base
    if split:
        assert len(compile_graph(Drawing(links,protected=('b',))).roads)==2
    bent = compile_graph(Drawing((Link('a','c',(a,(b[0],11.501),c)),)))
    assert bent.digest!=base.digest


def test_rounding_at_transformed_half_mm():
    points = ((3.0005,4.0015),(70.0005,14.0015))
    g = compile_graph(Drawing((Link('a','b',points),)))
    for deg in (17,90,213):
        t = math.radians(deg)
        rotated = tuple((1234+x*math.cos(t)-y*math.sin(t),
                         -2345+x*math.sin(t)+y*math.cos(t)) for x,y in points)
        h = compile_graph(Drawing((Link('x','y',rotated),)),Frame((1234,-2345),deg))
        assert g.digest==h.digest
