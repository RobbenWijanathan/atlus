import numpy as np
import pytest

from atlus.simulation.ann_v2_r2_labels import paired, summarize


def test_common_roads_only_and_strict_threshold():
    r = paired(np.array([np.nan,1.,0.,.8]), np.array([1.,1.,0.,.8]))
    assert r['common_share']==.75
    assert r['hot_jaccard']==1 and r['mae']==0
    assert r['correlation']==pytest.approx(1)
    assert paired(np.array([0.,.8]),np.array([0.,.8]))['hot_jaccard'] is None


def test_ignore_unobserved_and_undefined_pairs():
    with pytest.raises(ValueError):
        paired(np.array([0.,np.nan]),np.array([0.,0.]))
    r = paired(np.array([1.,1.]),np.array([0.,1.]))
    assert r['hot_jaccard']==.5 and r['correlation'] is None
    assert r['mae']==.5 and r['mse']==.5


def test_map_and_group_weighting():
    rows = [('a','a1',{'x':1.}),('a','a1',{'x':0.}),('a','a2',{'x':1.}),
            ('b','b1',{'x':0.}),('b','b1',{'x':None})]
    assert summarize(rows)['x']==dict(value=.375,groups=2,policies=4)
