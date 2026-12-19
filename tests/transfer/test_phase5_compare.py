import numpy as np
import pytest

from atlus.simulation.phase5_compare import coverage, intervals, contrast, ranks


def test_city_counts_do_not_count_two_windows_twice():
    info = dict(cities={str(i):{"2.5":"candidate","5.0":"candidate"} for i in range(9)},
                upper=9,candidates=9)
    result = coverage(dict(calibration=info, confirmation=info))
    assert result["calibration"]["sufficient"]
    assert not result["confirmation"]["sufficient"]
    info["cities"]["1"]["2.5"] = "pending"
    with pytest.raises(ValueError):
        coverage(dict(calibration=info,confirmation=info))


def test_paired_groups_stay_aligned():
    a = {k:dict(service=v) for k,v in zip("abc",[2,7,4])}
    b = {k:dict(service=a[k]["service"]-1) for k in "cba"}
    assert contrast(a,b,"service") == dict(gain=1,ci=[1,1],leave_one_out=[1,1])
    assert intervals(a)==intervals(dict(reversed(list(a.items()))))
    with pytest.raises(ValueError):
        contrast(a,{"a":b["a"]},"service")


def test_ranks_ties_and_constant():
    from types import SimpleNamespace
    y = np.zeros((4,2,2))
    y[:,0,0] = [1,2,2,4]
    p = SimpleNamespace(rows=[dict(width=5)]*4,group=np.arange(4),y=y)
    out = ranks(p,np.arange(4),-y)
    assert out["5/125"]["ties"] == [1,1]
    assert out["5/125"]["rho"] == pytest.approx(-1)
    assert out["5/2000"]["rho"] is None
