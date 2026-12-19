import pytest

from atlus.simulation.assess_batch import reconcile
from atlus.simulation.batch import speed
from atlus.simulation.matching import nearest, match
from atlus.simulation.streets import contains, buffered


def test_units_and_ambiguous_tags():
    assert speed("30 mph", "primary") == (pytest.approx(13.4112), False)
    assert speed("50 km/h", "secondary") == (pytest.approx(50/3.6), False)
    for tag in ("['30', '70']", "signals", "", "0"):
        assert speed(tag, "motorway") == (100/3.6, True)


def test_match_prefers_same_node_within_limit_and_checks_neighbour_cells():
    grid = {(0, 0): [('old', 1, 0)], (1, 0): [('new', 100, 0)]}
    assert nearest(grid, 99, 0, 'old') == ('old', 98)
    assert nearest(grid, 102, 0, 'old') == ('new', 2)
    assert nearest(grid, 201, 0, 'new') == (None, None)


def test_match_direction_offset_missing_and_collapsed(tmp_path):
    (tmp_path/'base.net.xml').write_text("""<net>
        <location projParameter="EPSG:3857" netOffset="10,15"/>
        <edge id="1" from="a" to="b"/>
        <edge id="2" from="b" to="c"/>
        <junction id="a" x="10" y="15"/>
        <junction id="b" x="233" y="15"/>
        <junction id="c" x="455" y="15"/>
        </net>""")
    t = dict(from_lon='0', from_lat='0', to_lon='0.004', to_lat='0',
             from_osm_node='a', to_osm_node='c')
    assert match(tmp_path, {'ok': t, 'reversed': dict(t, from_lon='0.004', to_lon='0'),
                            'same': dict(t, from_lon='0.002', to_lon='0.002')}) == {'ok': ('a','c')}
    text = (tmp_path/'matches.csv').read_text()
    assert ',same\n' in text and ',missing\n' in text


def test_reconcile_rejects_swapped_ids_and_partial_scores():
    row = dict(city_id='x', status='review', requested=2, routed=1, arrived=1,
               collisions=0, teleports=0, speed_kmh=None, mean_seconds=None)
    requests = [dict(request_id='a'),dict(request_id='b')]
    missing = [dict(request_id='b', reason='unrouted')]
    reconcile(row, requests, missing, ['a'])
    with pytest.raises(ValueError):
        reconcile(row, requests, missing, ['c'])
    with pytest.raises(ValueError):
        reconcile(dict(row, speed_kmh=45), requests, missing, ['a'])


def test_archive_needs_room_for_buffer():
    row = dict(min_lon=1, min_lat=2, max_lon=3, max_lat=4)
    assert contains((0,1,4,5), buffered(row))
    assert not contains((1,2,3,4), buffered(row))

def test_catalog_join_preserves_gaps_and_flags_restrictions(tmp_path, monkeypatch):
    import json
    from atlus.data import file_hash
    from atlus.simulation import batch_coverage as report

    monkeypatch.setattr(report, 'catalog', lambda: [{'city_id':'a'}, {'city_id':'b'}])
    (tmp_path/'coverage.csv').write_text('city_id,status\na,clean\nb,review\n')
    (tmp_path/'sources.json').write_text(json.dumps({
        'a': {'status':'extracted'}, 'b': {'status':'no_local_archive'}}))
    city = tmp_path/'a'
    city.mkdir()
    (city/'roads.osm').write_text('<osm/>')
    (city/'matches.csv').write_text('request_id,status\nx,matched\n')
    (city/'netconvert.log').write_text('Warning: restriction failed')
    (city/'result.json').write_text(json.dumps(dict(city_id='a', status='clean',
        requested=1, matched=1, routed=1, arrived=1, osm_sha256=file_hash(city/'roads.osm'))))
    output = tmp_path/'output.csv'
    report.coverage(tmp_path, tmp_path, [tmp_path], output)
    a,b = report.read_csv(output)
    assert a['restriction_warnings']=='True'
    assert b['street_status']=='no_local_archive' and b['street_arrived']==''
    (city/'roads.osm').write_text('<osm>changed</osm>')
    with pytest.raises(ValueError, match='Extract changed'):
        report.coverage(tmp_path, tmp_path, [tmp_path], output)
