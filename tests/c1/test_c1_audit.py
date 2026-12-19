"""Check the routing intervention, pause boundary, and projection independently."""

import numpy as np
import pytest
import torch
from atlus.simulation.c1_anchor import Network, offsets
from atlus.simulation.c1_audit_routes import project
from atlus.simulation.c1_campaign import choose, run
from atlus.simulation.c1_net import pack, Network as Original
from atlus.simulation.c1_adapter import features
from atlus.simulation.r4_demand import Domain
from atlus.simulation.r4_layouts import build, Design


def test_forecast_anchor_changes_only_head_and_uses_owners():
    torch.set_num_threads(2)
    graph = features(build(Design("grid", 4, 1)), Domain.square(1))
    data = pack([graph, graph], "G", "cpu")
    policy = Network("G").eval()
    policy.load_state_dict(Original("G").state_dict(), strict=True)
    data["base"] = torch.tensor([[0.7, 0.8], [0.2, 0.5]])
    owner = torch.tensor([1, 0, 0])
    with torch.no_grad():
        for t in policy.head[-1].parameters():
            t.zero_()
        for _ in range(2):
            result = policy(data, torch.ones(3, 7), owner)
            torch.testing.assert_close(result, data["base"][owner])
        assert not policy.head._forward_hooks
    assert torch.isfinite(offsets(torch.tensor([[0.0, 0.0], [1.0, 1.0]]))).all()


def test_order_and_bounds():
    x = np.array([[90, 70], [80, 110], [-1, 1], [35, 75], [-40, -10]])
    expected = [[80, 80], [80, 100], [0, 1], [35, 75], [0, 0]]
    np.testing.assert_allclose(project(x), expected)
    np.testing.assert_allclose(project(project(x)), expected)


def test_paused_milestone_never_prepares_snapshot(tmp_path):
    (tmp_path / "PAUSE").touch()
    for action in (choose, run):
        with pytest.raises(RuntimeError, match="paused"):
            action(400, tmp_path)
    assert not (tmp_path / "snapshot.json").exists()
