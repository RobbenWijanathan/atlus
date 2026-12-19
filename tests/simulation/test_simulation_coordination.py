import pytest

from atlus.simulation.coordination import offset, prepend, verify_phases, paired_interval


def test_offset():
    assert offset(10, 300, 10, 20, 90) == 30
    assert offset(0, 206.47, 8.94, 42, 90) == 2


def test_loading():
    rows = [dict(id='v', scheduled=0), dict(id='w', scheduled=900)]
    assert prepend(rows) == [dict(id='extra_v', scheduled=0), dict(id='v', scheduled=900),
                             dict(id='w', scheduled=1800)]


def test_controller():
    reference = ['G', 'r', 'r'] * 2
    verify_phases(reference, ['r', 'G', 'r'] * 2, 1, 3)
    with pytest.raises(ValueError):
        verify_phases(reference, reference, 1, 3)


def test_pairs():
    assert paired_interval([2, 2, 2, 2]) == (2, 2, 2)
    with pytest.raises(ValueError):
        paired_interval([1, 2])
