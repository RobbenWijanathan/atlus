import numpy as np
import pytest

from atlus.simulation.ann_probe import predict
from atlus.simulation.ann_split import partition
from atlus.simulation.assess_geometry import read
from atlus.simulation.geometry import REPORT


def test_split_manifest_is_order_invariant_and_parent_disjoint():
    cohort = read(REPORT/'geometry_cohort.csv')
    assigned = partition(cohort)
    assert assigned==partition(cohort[::-1])
    assert len(assigned)==342
    assert [{k:str(v) for k,v in r.items()} for r in assigned]==read(REPORT/'ann_split_v1.csv')
    groups = {}
    for r in assigned:
        spec = (r['role'],r['outer_fold'],r['acquisition_order'])
        assert groups.setdefault(r['group'],spec)==spec
        assert (r['original_split']=='confirmation')==(r['role']=='confirmation')
    assert len(groups)==329
    assert sum(v[0]=='calibration' for v in groups.values())==40
    assert sum(v[0]=='development' for v in groups.values())==164
    assert sum(v[0]=='pilot_train' for v in groups.values())==24
    assert sum(bool(r['acquisition_order']) and r['acquisition_order']<=48 for r in assigned)==51
    with pytest.raises(ValueError):
        partition(cohort[1:])


def test_probe_excludes_all_labels_in_same_group():
    groups = np.array([1,1,2,3,4])
    y = np.array([1.,20.,40.,60.,80.])
    x = np.arange(5.)[:,None]
    assert np.allclose(predict(np.empty((5,0)),y,groups)[:2],60)
    before = predict(x,y,groups)
    y[:2] = [77,99]
    np.testing.assert_allclose(before[:2],predict(x,y,groups)[:2])
    assert not np.allclose(before[2:],predict(x,y,groups)[2:])


def test_probe_accepts_constant_input_and_predicts_training_mean():
    y = np.array([0.,20.,40.,60.])
    estimate = predict(np.ones((4,2)),y,np.arange(4))
    np.testing.assert_allclose(estimate,(y.sum()-y)/3)
