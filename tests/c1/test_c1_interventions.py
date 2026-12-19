from collections import Counter
import numpy as np
import pytest
from atlus.simulation.c1_interventions import child, connector, flow, rebuild, setup
from atlus.simulation.r4_layouts import Design, build
from atlus.simulation.r4_demand import Domain


def test_intervention_identity_and_structure():
    g = build(Design("grid", 6, 1))
    domain = Domain.square(1)
    assert rebuild(g).digest == g.digest
    usage = flow(g, domain, "distributed")
    assert usage and usage == flow(g, domain, "distributed")
    idx = min(usage, key=lambda i: (-usage[i], i))
    plan = dict(close=idx, parent=g.digest, add=list(connector(g, domain, usage)))
    smaller = child(g, plan, "close")
    larger = child(g, plan, "add")
    assert len(smaller.arcs) == len(g.arcs) - len(g.roads[idx].arcs)
    assert len(larger.arcs) == len(g.arcs) + 2
    assert smaller.frame == larger.frame == g.frame
    assert len({smaller.digest, larger.digest, g.digest}) == 3
    with pytest.raises(ValueError, match="identity"):
        child(larger, plan, "close")
    for split in ("train", "calibration", "test"):
        with pytest.raises(ValueError, match="Invalid case"):
            setup(dict(split=split))


def test_no_forced_addition():
    g = build(Design("grid", 4, 10))
    with pytest.raises(ValueError, match="admissible"):
        connector(g, Domain.square(10), Counter({0: 1}))


def test_edit_difference_and_group_weighting():
    from atlus.simulation.c1_validation import matched, summarize_edits

    a = dict(
        graph="before",
        truth=[[[50, 70], [50, 70]], [[30, 50], [30, 50]]],
        pred={"N": [[55, 75], [32, 50]]},
    )
    b = dict(
        graph="after",
        truth=[[[52, 72], [54, 72]], [[34, 51], [28, 51]]],
        pred={"N": [[58, 78], [30, 51]]},
    )
    with pytest.raises(ValueError, match="Invalid intervention"):
        matched(a, a)
    y, z = matched(a, b)
    np.testing.assert_array_equal(y[:, :, 0], [[2, 4], [4, -2]])
    np.testing.assert_array_equal(z["N"][:, 0], [3, -2])
    rows = [(g, y[j], {k: v[j] for k, v in z.items()}) for g, j in (("x", 0), ("x", 1), ("y", 0))]
    r = summarize_edits(rows)
    assert r["opposite_repeat_signs"] == 1
    assert r["metrics"]["N"]["right"] == r["metrics"]["N"]["qualifying"] == 2
    assert r["metrics"]["N"]["service"] == 0.75
    assert r["metrics"]["no_change"]["service"] == 2.5


def test_fixed_context_closure_sensitivity_bound():
    from atlus.simulation.c1_protocol import Numerical, torch

    # Equal reachability and frame. Only the estimated static utility can change.
    frame = torch.ones(2, 4)
    context = torch.ones(2, 7)
    owner = torch.tensor([0, 1])
    base = torch.tensor([[0.73808853, 0.93457031], [0.73738747, 0.93457031]])
    logits = torch.logit(base[:, 0] / base[:, 1])
    bound = 25 * abs(logits[1] - logits[0])
    assert 0.112 < float(bound) < 0.113
    with torch.no_grad():
        model = Numerical().eval()
        for shift in (-10.0, -1.0, 0.0, 1.0, 10.0):
            model.head[-1].bias.fill_(shift)
            pred = model(dict(geometry=frame, base=base), context, owner)
            assert abs(float(pred[0, 1] - pred[1, 1])) < 1e-6
            delta = 100 * (pred[1, 0] - pred[0, 0])
            assert -bound - 1e-4 <= delta <= 1e-5
