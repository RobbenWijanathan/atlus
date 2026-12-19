"""C1 design and receipt invariants. No access to protected outcomes."""

from collections import Counter
import json
import pytest
from atlus.simulation import c1_plan as plan, c1_checkpoint as ck, c1_queue as queue
from atlus.simulation.c1_graphs import drawing
from atlus.simulation.c1_simulate import ORDER, trial, simulate
from atlus.simulation.graph_v2 import compile_graph, Frame


def test_progress_reader_does_not_abort_dispatch(monkeypatch):
    calls = []

    def busy(path, state):
        calls.append(path)
        if len(calls) != 3:
            raise PermissionError("open reader")

    monkeypatch.setattr(queue, "save", busy)
    monkeypatch.setattr(queue.time, "sleep", lambda _: None)
    assert queue.publish_progress({}) and len(calls) == 3
    assert not queue.publish_progress({}) and len(calls) == 11


def test_proportions_and_block_independence():
    a, b = list(plan.synthetic()), list(plan.synthetic(1))
    plan.check(a)
    assert a == list(plan.synthetic())
    assert len({r["id"] for r in a + b}) == 1000
    assert Counter(r["split"] for r in a) == dict(train=375, validation=50, calibration=25, test=50)
    for r in a:
        assert plan.EDGES[r["band"]] <= r["km"] < plan.EDGES[r["band"] + 1]
    assert len({r["design"]["seed"] for r in a}) == 500


def test_group_leakage():
    a = list(plan.synthetic())
    a[-1]["group"] = a[0]["group"]
    with pytest.raises(ValueError, match="Group"):
        plan.check(a)


def test_reserved_never_simulated():
    for split in ("calibration", "test"):
        with pytest.raises(ValueError, match="Protected"):
            simulate(
                dict(id="x", split=split, seeds=[1, 2], loads=[100], pattern="local", policy="PFA"),
                0,
                "lock",
            )


def test_scale_and_full_priority():
    a = list(plan.synthetic())
    row = dict(id="urban", kind="full", group="real", area=28.0, band=-1, split="train")
    rank = queue.priority(a + [row])
    assert min(rank, key=rank.get) == "urban"
    assert len({r["band"] for r in a if rank[r["id"]][0] == 0}) == 8
    obj, domain = drawing(a[0])
    g = compile_graph(obj, Frame(half_m=500 * a[0]["km"]))
    assert g.arcs and abs(domain.km2 - a[0]["area"]) < 1e-6


def test_repeats_and_exports():
    r = dict(id="real", loads=[50, 100, 200, 400, 800], seeds=[1, 2], policy="PFA", pattern="cross")
    recs = [
        dict(trial(r, i), points=70 + 2 * rep, completion=80, state="clear", sha=str(i))
        for i, (level, rep) in enumerate(ORDER)
    ]
    assert len(set(ORDER)) == 10
    assert ck.paired(r, recs[:3]) == []
    early = ck.paired(r, recs[:5])
    assert [x["offered"] for x in early] == [50, 800]
    assert early[0]["score"] == 71 and early[0]["score_se"] == 1
    assert len(ck.paired(r, recs)) == 5
    recs[2]["seed"] = 1
    with pytest.raises(ValueError, match="Pairing"):
        ck.paired(r, recs)


def test_invalid_receipt_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(ck, "RUNS", tmp_path)
    r = dict(id="a", loads=[50], seeds=[1, 2], pattern="local", policy="PFA")
    (tmp_path / "a").mkdir()
    (tmp_path / "a/0.json").write_text(json.dumps(dict(lock="wrong")))
    with pytest.raises(ValueError, match="Unverified"):
        ck.verify_record(r, dict(graph="g"), 0, "locked", False)


def test_checkpoint_gate_and_city_weighting():
    from atlus.simulation.c1_watch import eligible, group_mean

    state = dict(
        paired_by_source=dict(train_full=5, train_synthetic=95, validation_crop=20),
        ready_bands={s: list(range(5)) for s in ("train", "validation")},
    )
    assert eligible(state) == 0
    state["paired_by_source"]["validation_full"] = 1
    assert eligible(state) == 100
    state["ready_bands"]["train"] = [0, 1]
    assert eligible(state) == 0
    assert group_mean([[0], [0], [9]], [("a",), ("a",), ("b",)])[0] == 4.5


def test_timed_reference(tmp_path):
    from atlus.simulation.c1_watch import evaluate

    coverage = []
    for split in ("train", "validation"):
        scores = []
        for i in range(6):
            k = f"{split}{i}"
            coverage.append(
                dict(
                    id=k,
                    group=k,
                    kind="full",
                    band=-1,
                    split=split,
                    km=i + 1,
                    area=(i + 1) ** 2,
                    arcs=20 + i,
                    nodes=10 + i,
                    pattern="local",
                )
            )
            for level in (0, 4):
                scores.append(
                    dict(id=k, level=level, offered=10 + level, score=i + level, completion=50 + i)
                )
        ck.table(tmp_path / (split + "_labels.csv"), scores, list(scores[0]))
    ck.table(tmp_path / "coverage.csv", coverage, list(coverage[0]))
    ck.save(
        tmp_path / "manifest.json",
        dict(files={p.name: ck.d.sha(p) for p in tmp_path.glob("*.csv")}),
    )
    evaluate(tmp_path)
    result = json.loads((tmp_path / "reference.json").read_bytes())
    assert result["metrics"]["full"]["groups"] == 6
    assert result["validation_rows"] == 12
    (tmp_path / "coverage.csv").write_text("drift")
    with pytest.raises(ValueError, match="drift"):
        evaluate(tmp_path)
