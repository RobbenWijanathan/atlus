import pytest
from atlus.simulation.demand import requests, score


def test_repeatable():
    rows = requests(101)
    assert len(rows) == len({r['id'] for r in rows}) == 180
    assert rows == requests(101)
    assert rows != requests(102)
    assert sum(900 <= r['scheduled'] < 4500 for r in rows) == 120
    assert [r['scheduled'] for r in rows] == sorted(r['scheduled'] for r in rows)


def test_entry_wait_and_backlog():
    row = [{'id': 'v', 'scheduled': 900}]
    trip = {'id': 'v', 'depart': '915', 'arrival': '960', 'vaporized': ''}
    assert score(row, [trip], 0)['seconds'] == 60
    assert score(row, [], 0)['seconds'] is None
    assert score(row, [trip], 1)['seconds'] is None
    with pytest.raises(ValueError):
        score(row, [trip, trip], 0)
