import json
from pathlib import Path

import pytest
from atlus.simulation.network import validate_site, intersects, audit_refs


def test_crossing():
    assert intersects((-2, 0), (2, 0), (-1, -1, 1, 1))
    assert not intersects((-2, 0), (0, 3), (-1, -1, 1, 1))


def test_bad_site():
    site = json.loads(Path('configs/simulation/kingsland.json').read_text())
    validate_site(site)
    for patch in (dict(side='wrong'), dict(core=site['bounds']),
                  dict(movements=site['movements'] * 2) if site['movements'] else dict(side='')):
        with pytest.raises(ValueError):
            validate_site(site | patch)


def test_missing_member(tmp_path):
    p = tmp_path / 'tiny.osm'
    p.write_text('<osm><relation id="1"><member type="way" ref="2"/></relation></osm>')
    with pytest.raises(ValueError, match="Missing"):
        audit_refs(p)
