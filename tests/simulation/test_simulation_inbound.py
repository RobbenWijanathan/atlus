import numpy as np
import pytest

from atlus.simulation.assess_inbound import matched, verify_stats, audit_city
from atlus.simulation.geometry import score
from atlus.simulation.sensitivity import utilities


def test_thresholds_and_censored_utility():
    d = np.array([4000]*4)
    t = np.array([6,12,24,np.inf])
    u = utilities(d,t,40,4)
    np.testing.assert_allclose(u,[100,200/3,0,0])
    assert u.mean()==pytest.approx(score(d*.0015,t))
    assert (utilities(d,t,30,4)>=u).all()
    assert (utilities(d,t,50,4)<=u).all()
    assert (utilities(d,t,40,3)<=u).all()
    assert (utilities(d,t,40,5)>=u).all()
    with pytest.raises(ValueError):
        utilities(d,t,40,1)


def test_pairing_includes_reachability_and_schedule():
    record = {'x':(('10','2030'),False)}
    matched(record,dict(record,y=(('10','1200'),True)))
    for bad in ({},{'x':(('10','2030'),True)},{'x':(('11','2030'),False)}):
        with pytest.raises(ValueError):
            matched(record,bad)


def test_balance_includes_waiting_outside_network(tmp_path):
    (tmp_path/'stats.xml').write_text(
        '<statistics><vehicles loaded="4" inserted="3" running="1" waiting="1"/>'
        '<teleports total="0"/><safety collisions="0"/></statistics>')
    row = dict(requested=6,teleports=0,collisions=0)
    outcomes = dict(unfinished=1,arrived=2,no_path=2,not_inserted=1)
    verify_stats(tmp_path,row,outcomes)
    with pytest.raises(ValueError):
        verify_stats(tmp_path,row,dict(outcomes,not_inserted=0))
    with pytest.raises(ValueError):
        verify_stats(tmp_path,dict(row,requested=4),outcomes)


def test_missing_cell_prevents_integration(tmp_path):
    rows = [dict(requested=n,work='inbound',seed=101,city_id=tmp_path.name,status='unsupported')
            for n in (250,1000,4000,16000)]
    assert all(r['common_points']=='' for r in audit_city(tmp_path,rows))
    with pytest.raises(ValueError):
        audit_city(tmp_path,rows[:-1])
