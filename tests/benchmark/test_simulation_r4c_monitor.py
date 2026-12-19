from datetime import datetime, timedelta
import pytest

torch = pytest.importorskip('torch')
from atlus.simulation.r4c_monitor import JOBS, WIB, forecast, verified, metrics
import numpy as np
from types import SimpleNamespace


def test_shared_metrics():
    panel = SimpleNamespace(y=np.zeros((2,2,4)),primary=np.array([True,False]),
                            delta=np.zeros(2),average=lambda ids,x:x.mean())
    y = np.array([[[.1,.2,.3]]*2,[[.2,.4,.5]]*2])
    for output in (y,np.pad(y,((0,0),(0,0),(0,1)),constant_values=1)):
        assert metrics(panel,np.arange(2),output,np.array([.01,.03]))==pytest.approx([10,1,40,2])
from atlus.simulation.r4b_data import digest


def test_deadline_forecast():
    now = datetime(2026,12,17,21,tzinfo=WIB)
    jobs = {'V1-71':dict(seconds=480,epoch=120,finished=True)}
    assert forecast(jobs,now) is None
    jobs['G1-71'] = dict(seconds=200,epoch=20,finished=False)
    seconds = 5*60+1.2*(2*120*4+(3*120-20)*10)
    assert forecast(jobs,now)==now+timedelta(seconds=seconds)
    assert forecast(jobs,now,160,1.5)>forecast(jobs,now)
    jobs['G1-71'].update(seconds=1200,epoch=120)
    assert forecast(jobs,now)==now+timedelta(seconds=5*60+1.2*(960+2800))
    assert forecast({k:dict(seconds=480,epoch=120,finished=True) for k in JOBS},now)==now


def test_validated_fallback(tmp_path):
    file = tmp_path/'temp'
    state = dict(signature=['V'],train=[.1]*5,seconds=[4]*5,history={5:.2})
    torch.save(state,file)
    file.rename(tmp_path/('005-'+digest(file)+'.pt'))
    (tmp_path/'010-incomplete.pt').write_bytes(b'broken')
    assert verified(tmp_path,['V'])==state
    with pytest.raises(ValueError):
        verified(tmp_path,['G'])
