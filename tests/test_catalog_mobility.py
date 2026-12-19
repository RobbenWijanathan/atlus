import numpy as np
import pytest

from atlus.simulation.tiles import tiles, catalog
from atlus.simulation.mobility import distribute, route_flows, normalize


def test_global_inventory():
    assert len(catalog()) == 342
    assert len(tiles((-0.1,51.51,0.1,51.6))) == 2
    assert normalize("São Paulo") == "sao paulo"


def test_destination_weights():
    distance = np.array([[0., 1000., 1000.], [1000., 0., 1500.], [1000., 2000., 0.]])
    matrix = distribute(distance, np.array([3., 1., 0.]), np.array([3., 1., 4.]))
    np.testing.assert_allclose(matrix.sum(axis=1), [.75,.25,0.])
    assert np.all(matrix.diagonal()==0)
    assert matrix[0,2] == pytest.approx(4*matrix[0,1])
    with pytest.raises(ValueError):
        distribute(distance, np.ones(3), np.zeros(3))


def test_shared_paths():
    # 0 -> 1 -> 2, equal shares ending on either downstream node
    flows = route_flows(np.array([0]), np.array([1,2]), np.array([[0.,1.,2.]]),
                         np.array([[-9999,0,1]]), np.array([[.5,.5]]))
    assert flows[0,1] == 1 and flows[1,2] == .5


def test_seeded_spatial_requests():
    from atlus.simulation.sample_catalog import sample
    data = dict(probabilities=np.array([[0.,1.],[0.,0.]]), origins=np.arange(2),
                destinations=np.arange(2), nodes=np.array(['a','b']),lonlat=np.array([[5.,6.],[7.,8.]]))
    rows=sample(data,'test',50,101)
    assert rows==sample(data,'test',50,101)
    assert rows!=sample(data,'test',50,102)
    assert len(rows)==50
    assert all(r[2:4]==('a','b') and 0<=r[1]<3600 for r in rows)


def test_counter_screen():
    from atlus.simulation.assess_catalog import station_screen
    obs = [dict(station=i,city_id='x',distance_m=20,u=i,v=i+1,observed_daily=i,
                modeled=i,uniform=3-i) for i in range(3)]
    repeat = dict(obs[0],station=99,distance_m=50)
    check, = station_screen(obs+[repeat],75)
    assert check['stations']==3
    assert check['modeled']==1 and check['uniform']==-1
    assert station_screen(obs,10)==[]
