import pytest
import json
from pathlib import Path

from atlus.simulation.corridor import allocate, generate, summarize, routing


def config():
    return json.loads(Path("configs/simulation/kingsland_demand.json").read_text())


def test_conservation():
    assert allocate(3, {"a": 50, "b": 50}) == {"a": 2, "b": 1}
    for shares in ({"a": 99}, {"a": -1, "b": 101}):
        with pytest.raises(ValueError):
            allocate(4, shares)
    cfg = config()
    for load in cfg["loads"]:
        rows = generate(cfg, load, 101)
        assert rows == generate(cfg, load, 101)
        assert rows != generate(cfg, load, 102)
        assert len({r["id"] for r in rows}) == len(rows)
        assert {r["type"] for r in rows} == {"car", "van"}
        for i, pct in enumerate(cfg["profile_percent"]):
            for gate, volume in cfg["per_quarter"].items():
                assert sum(r["scheduled"] // 900 == i and r["origin"] == gate
                           for r in rows) == (volume * pct * load + 5000) // 10000


def test_missing_path():
    class Missing:
        def getEdge(self, key):
            return None

        def getFastestPath(self, *args, **kwargs):
            return None, float('inf')
    with pytest.raises(ValueError, match="No path"):
        routing(config(), Missing())


def test_uninserted():
    rows = [dict(id="v", scheduled=905, origin="S", destination="D", type="car")]
    report, ledger = summarize(rows, [], 0)
    assert report["seconds"] is None
    assert ledger[0]["status"] == "uninserted"
    report, ledger = summarize(rows, [dict(id="v", depart="910", arrival="975")], 0)
    assert report["seconds"] == 70
    assert ledger[0]["entry_delay"] == 5
    assert not summarize(rows, [dict(id="v", depart="910", arrival="975")], 1)[0]["passed"]
