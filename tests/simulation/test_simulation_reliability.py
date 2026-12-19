import numpy as np
import pytest

from atlus.simulation.audit_repetitions import trace
from atlus.simulation.reliability import components, heldout_rmse
from atlus.simulation.repeat_inbound import BANKS, engines


def test_nested_variance_and_precision():
    # Bank means 1, 3, 5 have sample variance 4. Each pair has variance 2.
    result = components([[0,2],[2,4],[4,6]])
    assert result['within']==2
    assert result['bank_raw']==3
    assert result['bank_mean_var']==4
    assert result['se']==pytest.approx((4/3)**.5)
    assert result['mean_seed_gap']==2
    assert result['meets_precision']==0


def test_signed_components_do_not_silently_change_interval():
    r = components([[2,4],[4,2],[2,4]])
    assert r['within']==2
    assert r['bank_raw']==-1
    assert r['bank_nonnegative']==0
    assert r['half_width']==0
    for invalid in ([[1,2]],[[1],[2]],[[1,2],[3,np.nan]]):
        with pytest.raises(ValueError):
            components(invalid)


def test_paired_change_preserves_covariance():
    a = np.array([[4,7],[8,1],[10,7],[1,3],[0,10]])
    b = a+2
    assert components(b-a)['mean']==2
    assert components(b-a)['se']==0


def test_predict_an_independent_bank():
    a = np.array([[[1,3],[2,4]],[[2,4],[1,3]]])
    assert heldout_rmse(a)==pytest.approx(2**.5)
    assert len({d for b in BANKS for d in engines(b)})==10


def test_time_series_preserves_waiting_and_reports_plateau(tmp_path):
    def make(remove):
        steps = ''.join(f'<step time="{i}" running="3" waiting="2"/>'
                        for i in range(0,7200,60) if i!=remove)
        (tmp_path/'summary.xml').write_text('<summary>'+steps+'</summary>')
    make(-1)
    assert trace(tmp_path,3,2)['flat_final_30m']==1
    assert trace(tmp_path,3,1)['active_7200']==4
    with pytest.raises(ValueError):
        trace(tmp_path,3,3)
    make(60)
    with pytest.raises(ValueError):
        trace(tmp_path,3,2)


def test_queue_contrasts_are_paired_by_bank():
    from atlus.simulation.reliability import queue_contrasts

    scores = np.array([[[30,50],[55,51]]])
    backlog = np.array([[[.1,0],[.12,.15]]])
    r = queue_contrasts(scores,backlog,.1)
    assert r['severe_runs']==3 and r['discordant_pairs']==1
    assert r['median_gap_concordant']==4 and r['median_gap_discordant']==20
    assert r['discordant_ss_fraction']==pytest.approx(400/416)
    assert queue_contrasts(scores,backlog,.2)['median_gap_discordant'] is None
