import numpy as np
import pytest

from atlus.data import file_hash, write_json
from atlus.simulation.campaign_v2 import RAW, check_pairs, evidence, name, validate_files
from atlus.simulation.overlap_v2 import bounds, candidates, centered, georef, grid
from atlus.simulation.geometry import table


def test_distance_bounds_and_translated_duplicate():
    a = np.array([[[0.,0.],[100.,0.]],[[20.,70.],[20.,30.]]])
    b = a[::-1,::-1]+[12345,-23456]
    assert bounds(a,b)[1]==0.
    assert bounds(centered(a),centered(b))[0]>.90
    assert list(candidates([grid(centered(a)),grid(centered(b))]))==[(0,1)]
    assert bounds(a,a+[0,9.99])[0]>.90
    assert bounds(a[:1],a[:1]+[0,10.01])[1]<.90
    assert bounds(a[:1],a[:1]+[0,10.])[0]<=.90<=bounds(a[:1],a[:1]+[0,10.])[1]
    # One almost completely contained map is insufficient for a symmetric hit.
    assert bounds(a[:1],a)[0]>.90 and bounds(a,a[:1])[1]<.90


def test_common_projection_and_cell_boundary():
    a,b = dict(lat=0,lon=179.99999),dict(lat=0,lon=-179.99999)
    sx,sy,delta = georef(a,b)
    assert np.allclose(delta,[2.2264,0.])
    lines = np.array([[[-33.,0.],[-32.1,0.]],[[31.,1.],[32.,1.]]])
    assert list(candidates([grid(lines),grid(lines+[9.,0.])]))==[(0,1)]


def test_campaign_manifest_and_partial_failure(tmp_path):
    cfg = evidence()
    assert len(cfg['cells'])==4668
    assert len({name(c) for c in cfg['cells']})==4668
    assert sum(c['load'] for c in cfg['cells'])==13776000
    with pytest.raises(ValueError,match='Incomplete'):
        validate_files(tmp_path,{})
    for key in RAW:
        (tmp_path/key).write_bytes(b'ok')
    hashes = {key:file_hash(tmp_path/key) for key in RAW}
    validate_files(tmp_path,hashes)
    (tmp_path/'links.xml.gz').write_bytes(b'')
    with pytest.raises(ValueError,match='Changed output'):
        validate_files(tmp_path,hashes)


def test_nested_driver_streams(tmp_path):
    base = dict(city_id='a',policy='PFA',load=4000,bank=1,engine=1)
    cells = [base,dict(base,engine=2),dict(base,bank=2),dict(base,policy='SFA')]
    for c in cells:
        folder = tmp_path/name(c)
        write_json(folder/'verified.json',dict(inherited=False))
        table(folder/'requests.csv',[dict(id=0,scheduled=c['bank'],distance=3000,edge_from=0,
            edge_to=1,from_m=2,to_m=3,status='pending')])
        (folder/'drivers.xml').write_text(
            f'<routes><vehicle id="0" speedFactor="{c["engine"]}"><route edges="e0 e1"/></vehicle></routes>')
    check_pairs(tmp_path,cells)
    data = (folder/'drivers.xml').read_text()
    for needle,sub in [('e0 e1','e9 e1'),('speedFactor="1"','speedFactor="2"')]:
        (folder/'drivers.xml').write_text(data.replace(needle,sub))
        with pytest.raises(ValueError,match='Unpaired'):
            check_pairs(tmp_path,cells)
