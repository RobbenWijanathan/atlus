"""C1 multiscale ingestion, graph semantics and deterministic checkpoint continuation."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import shapely as sh
import torch
from atlus.simulation.c1_adapter import features
from atlus.simulation.c1_net import Network, pack, average
from atlus.simulation.c1_train import Dataset, fit, latest, metrics
from atlus.simulation.r4_demand import Domain
from atlus.simulation.r4_layouts import build, Design


def example(width=1):
    g = build(Design("grid", 4, width))
    area = sh.box(-500 * width, -500 * width, 500 * width, 500 * width).difference(
        sh.box(0, 0, 400 * width, 400 * width)
    )
    return features(g, Domain(area, (0.0, 0.0), "closed"))


def test_geometry_scale_and_irregular_domain():
    a, b = example(1), example(20)
    assert not a["mask"].all() and a["mask"].any()
    np.testing.assert_array_equal(a["mask"], b["mask"])
    np.testing.assert_array_equal(a["region"], b["region"])
    np.testing.assert_allclose(np.expm1(b["road"][:, 0]) / np.expm1(a["road"][:, 0]), 20, rtol=1e-5)
    assert np.isclose(b["geometry"][0] / a["geometry"][0], 20)


def test_factorized_legal_neighbors():
    a = example()
    u, v = [torch.tensor(a[k]).long() for k in ("u", "v")]
    x = torch.randn(len(v), 6)
    expected = torch.stack([x[v == i].mean(0) for i in u])
    torch.testing.assert_close(average(x, v, int(a["nodes"]))[u], expected)


@pytest.mark.parametrize("kind", ["G", "C"])
def test_mixed_sizes_and_bounded_output(kind):
    torch.set_num_threads(2)
    net = Network(kind).eval()
    a, b = example(1), example(10)
    ctx = torch.ones(3, 7)
    with torch.no_grad():
        y = net(pack([a, b], kind, "cpu"), ctx, torch.tensor([0, 1, 1]))
        single = net(pack([b], kind, "cpu"), ctx[:1], torch.tensor([0]))
    torch.testing.assert_close(single, y[1:2], rtol=1e-4, atol=1e-5)
    assert torch.all((0 <= y[:, 0]) & (y[:, 0] <= y[:, 1]) & (y[:, 1] <= 1))


def fixture(folder):
    (folder / "maps").mkdir()
    rows = []
    for i in range(4):
        path = folder / "maps" / f"r{i}.npz"
        np.savez(path, **example(i + 1))
        rows.append(
            dict(
                id=f"r{i}",
                group=str(i),
                split="train" if i < 3 else "validation",
                area=(i + 1) ** 2,
                targets=[[0, 40, 70, 90], [4, 640, 40, 50]],
                pattern=i,
                kind="synthetic",
                band=1,
                sha=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    file = folder / "panel.json"
    file.write_text(json.dumps(dict(records=rows, milestone=0)))
    return rows, file


def test_no_reserve_or_group_crossing(tmp_path):
    rows, file = fixture(tmp_path)
    for change in (dict(split="test"), dict(group="0"), dict(targets=[[0, 40, 50, 60]])):
        file.write_text(
            json.dumps(dict(records=rows[:-1] + [dict(rows[-1], **change)], milestone=0))
        )
        with pytest.raises(ValueError):
            Dataset(tmp_path)


def test_interruption_and_model_lock(tmp_path, monkeypatch):
    monkeypatch.setattr("atlus.simulation.c1_train.DEADLINE", float("inf"))
    fixture(tmp_path)
    d = Dataset(tmp_path)
    base = tmp_path / "resume"
    with pytest.raises(ValueError):
        fit(d, "G", 71, base, "cpu")
    fit(d, "G", 71, base, "cpu", limit=1, check=True)
    bad = base / "00009-abc.pt"
    bad.write_bytes(b"torn")
    assert latest(base).name.startswith("00001-")
    bad.unlink()
    with pytest.raises(ValueError, match="Wrong snapshot"):
        fit(d, "G", 72, base, "cpu", limit=2, check=True)
    a = fit(d, "G", 71, base, "cpu", limit=2, check=True)
    b = fit(d, "G", 71, tmp_path / "full", "cpu", limit=2, check=True)
    for k, x in a["model"].items():
        torch.testing.assert_close(x, b["model"][k], rtol=0, atol=0)


def test_city_weighting_and_endpoint_isolation():
    meta = [dict(group=g, kind="crop", band=1, split="validation") for g in ("a", "a", "b")]
    y = np.array(
        [[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [2, 4, 0, 0, 10, 10], [2, 2, 0, 0, 90, 90]]
    )
    assert metrics(y, meta)["endpoints"]["service_mae"] == 5


def test_matched_gain_uses_paired_cities_and_distinct_loads():
    from atlus.simulation.c1_compare import slices, summarize

    cases = {
        (x, l): (g, k, 1, 50, 80)
        for x, g, k in [
            ("a", "X", "crop"),
            ("b", "X", "full"),
            ("c", "Y", "crop"),
            ("d", "Z", "synthetic"),
        ]
        for l in (0, 4)
    }
    buckets = slices(cases)
    before = np.array([[0, 1], [0, 3], [0, 1], [0, 3], [10, 1], [10, 3], [90, 1], [90, 3]])
    r = summarize(buckets["real"], np.zeros_like(before), before)
    assert r["groups"] == 2 and r["gain"] == [5.0, 2.0] and "interval95" not in r
    assert summarize(buckets["real_level4"], before)["completion"] == 3
    assert summarize(buckets["full"], before)["groups"] == 1
    assert summarize(buckets["synthetic_band1"], before)["service"] == 90


def test_source_balance_preserves_data_and_group_weights(tmp_path):
    from atlus.simulation.c1_balance import Dataset as Balanced, policy

    rows, file = fixture(tmp_path)
    rows[0].update(kind="crop", group="city")
    rows[1].update(kind="full", group="city")
    rows[2]["targets"].append([2, 120, 51, 66])
    # A second synthetic group changes the control to 1/3 real, 2/3 synthetic.
    other = dict(rows[2], id="extra", group="extra")
    (tmp_path / "maps" / "extra.npz").write_bytes((tmp_path / "maps" / "r2.npz").read_bytes())
    rows.append(other)
    doc = dict(records=rows, milestone=200, source_weights=policy())
    file.write_text(json.dumps(doc))
    base, alt = Dataset(tmp_path), Balanced(tmp_path)
    assert np.isclose(base.weights[0], 1 / 6)
    assert alt.weights == {0: 0.25, 1: 0.25, 2: 0.25, 3: 1.0, 4: 0.25}
    assert list(base.batches("train", 71)) == list(alt.batches("train", 71))
    for k in ("C", "G"):
        *_, w, keys = alt.batch(alt.splits["train"], k, "cpu")
        assert np.isclose(sum(float(a) for a, (i, l) in zip(w, keys) if i in (0, 1)), 0.5)
        assert np.isclose(float(w.sum()), 1.0)
    rows[2]["group"] = "city"
    file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="spans sources"):
        Balanced(tmp_path)
    doc["source_weights"]["real"] = 0.9
    file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="implementation changed"):
        Balanced(tmp_path)


def test_cumulative_warm_start(tmp_path, monkeypatch):
    from atlus.simulation.c1_continue import initialize, validate_extension

    monkeypatch.setattr("atlus.simulation.c1_train.DEADLINE", float("inf"))
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    rows, file = fixture(old)
    more, later = fixture(new)
    more[0]["targets"].append([2, 160, 55, 70])
    before = dict(adapter="abc", milestone=100, records=rows)
    after = dict(adapter="abc", milestone=200, records=more)
    file.write_text(json.dumps(before))
    later.write_text(json.dumps(after))
    with pytest.raises(ValueError):
        validate_extension(before, dict(after, arm="synthetic"))
    with pytest.raises(ValueError):
        validate_extension(before, dict(after, records=more[:-1]))
    with pytest.raises(ValueError):
        validate_extension(before, before)
    from atlus.simulation.c1_train import signature, sha

    src, dest = tmp_path / "source", tmp_path / "target"
    src.mkdir()
    model = Network("G")
    state = dict(
        done="cap",
        selected=3,
        weights=model.state_dict(),
        signature=signature(old, "G", 71) + [False],
    )
    tmp = src / "tmp"
    torch.save(state, tmp)
    tmp.replace(src / ("00004-" + sha(tmp) + ".pt"))
    initial = initialize(old, new, src, dest, "G")
    checkpoint = torch.load(initial, map_location="cpu", weights_only=True)
    assert checkpoint["lineage"]["selected"] == 3 and not checkpoint["optimizer"]["state"]
    for key, w in state["weights"].items():
        torch.testing.assert_close(checkpoint["model"][key], w, rtol=0, atol=0)
    assert initialize(old, new, src, dest, "G") == initial


def test_domains_do_not_share_training_or_stopping(tmp_path):
    from atlus.simulation.c1_domains import subset
    from atlus.simulation.c1_transfer import source, paired, report

    rows, file = fixture(tmp_path)
    for i, r in enumerate(rows):
        r["kind"] = "synthetic" if i % 2 else "crop"
        r["split"] = "train" if i < 2 else "validation"
    file.write_text(json.dumps(dict(records=rows)))
    for arm in ("real", "synthetic"):
        docs = json.loads((subset(tmp_path, arm) / "panel.json").read_bytes())
        assert {source(r["kind"]) for r in docs["records"]} == {arm}
        assert {r["split"] for r in docs["records"]} == {"train", "validation"}
    keys = [
        (group, kind, 0, l)
        for group, kind in [("a", "crop"), ("a", "full"), ("b", "synthetic")]
        for l in (0, 4)
    ]
    err = {k: np.full((6, 2), i, dtype=float) for i, k in enumerate(("real", "mixed", "synthetic"))}
    assert report(keys, err["mixed"])["real"]["groups"] == 1
    assert paired(keys, err)["real_to_mixed_on_real"]["gain"] == -1


def restored(tmp_path):
    from atlus.simulation.c1_protocol import specification
    from atlus.simulation.c1_routing import recipe

    rows, file = fixture(tmp_path)
    for i, r in enumerate(rows):
        r.update(kind="synthetic" if i % 2 else "crop", split="train" if i < 2 else "validation")
    rows[0]["targets"].insert(1, [2, 160, 45, 70])
    protocol = specification()
    anchor = dict(
        implementation=protocol["files"]["c1_anchor"],
        recipe=recipe(),
        values={r["id"]: [60.0, 75.0] for r in rows},
    )
    doc = dict(
        records=rows,
        protocol=protocol,
        anchor=anchor,
        arm="mixed",
        weighting="group",
        adapter="fixture",
        track="study",
        milestone=100,
    )
    file.write_text(json.dumps(doc))
    return doc


def test_restored_numerical_input_and_label_parity(tmp_path):
    from atlus.simulation.c1_protocol import Dataset, network
    from atlus.simulation.c1_evaluation import table

    restored(tmp_path)
    d = Dataset(tmp_path)
    m, x, o, y, w, keys = d.batch([0, 1], "N", "cpu")
    assert set(m) == {"geometry", "base"} and x.shape == (5, 7) and m["geometry"].shape == (2, 4)
    for k in "GC":
        spatial, *batch = d.batch([0, 1], k, "cpu")
        assert batch[-1] == keys
        for a, b in zip(batch[:-1], [x, o, y, w], strict=True):
            torch.testing.assert_close(a, b)
        for name in m:
            torch.testing.assert_close(m[name], spatial[name])
    xx, yy, bb, ww = table(d, "train")
    np.testing.assert_allclose(xx, torch.cat([x, m["geometry"][o]], 1))
    np.testing.assert_allclose(yy, y * 100)
    np.testing.assert_allclose(bb, m["base"][o] * 100)
    np.testing.assert_allclose(ww, w)
    model = network("N")
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    torch.testing.assert_close(model(m, x, o), m["base"][o])


def test_restored_matrix_and_continuation_guards(tmp_path, monkeypatch):
    from atlus.simulation import c1_release as release
    from atlus.simulation.c1_continue import validate_extension
    from atlus.simulation.c1_protocol import validate
    from copy import deepcopy

    monkeypatch.setattr(release, "HOME", tmp_path / "experiments")
    full = tmp_path / "panel"
    full.mkdir()
    doc = restored(full)
    jobs = release.matrix(full, "GCNT", ["real", "synthetic", "mixed"], 71)
    assert len(jobs) == 12
    tasks = [release.check_task(p) for p in jobs.values()]
    assert len({t["evaluation_sha"] for t in tasks}) == 1
    assert len({t["panel_sha"] for t in tasks}) == 3
    for task in tasks:
        assert task["assessment"] == 2 and task["selection"] == task["train"] == 1 + (
            task["arm"] == "mixed"
        )
    after = deepcopy(doc)
    after["records"][1]["targets"].append([2, 160, 55, 65])
    validate_extension(doc, after)
    with pytest.raises(ValueError, match="policy"):
        validate_extension(doc, dict(after, weighting="balanced"))
    after["anchor"]["values"]["r0"][0] += 1
    with pytest.raises(ValueError, match="prior"):
        validate_extension(doc, after)
    after["records"][0]["split"] = "test"
    with pytest.raises(ValueError, match="protected"):
        validate(after)
    folder = jobs["real", "N"]
    job = release.read(folder / "task.json")
    panel = Path(job["panel"]) / "panel.json"
    bad = release.read(panel)
    bad["records"][0]["targets"][0][2] += 1
    panel.write_text(json.dumps(bad))
    (folder / "task.json").write_text(json.dumps(dict(job, panel_sha=release.d.sha(panel))))
    with pytest.raises(ValueError, match="common panel"):
        release.check_task(folder)


def test_restored_mixed_summary_distinguishes_group_and_source_means():
    from atlus.simulation.c1_evaluation import report, cases

    rows = [
        dict(
            group=g,
            kind=k,
            split="validation",
            band=0,
            pattern=0,
            targets=[[0, 40, 0, 90], [2, 160, 0, 90], [4, 640, 0, 90]],
        )
        for g, k in (("a", "crop"), ("a", "full"), ("b", "synthetic"), ("c", "synthetic"))
    ]
    predictions = np.array(
        [[i, l, y, c, 80 if l == 2 else 9 * (i < 2), 90] for i, l, y, c in cases(rows)]
    )
    r = report(rows, predictions)
    assert r["real"]["service"] == 9 and r["synthetic"]["service"] == 0
    assert r["mixed"]["service"] == 3 and r["balanced_mixed"]["service"] == 4.5
    assert r["full"]["groups"] == 1 and r["level2"]["service"] == 80
    predictions[0, 4] = 91
    with pytest.raises(ValueError, match="Invalid prediction"):
        report(rows, predictions)


def test_numerical_checkpoint_selection_is_source_only_and_replays_on_both(tmp_path, monkeypatch):
    from atlus.simulation import c1_release as release, c1_protocol as protocol, c1_train
    from atlus.simulation.c1_evaluation import verify, verified
    import shutil

    full = tmp_path / "full"
    full.mkdir()
    restored(full)
    monkeypatch.setattr(release, "HOME", tmp_path / "jobs")
    monkeypatch.setattr(c1_train, "DEADLINE", float("inf"))
    monkeypatch.setattr(c1_train, "MAX_EPOCH", 2)
    job = release.matrix(full, "N", ["real"], 71)["real", "N"]
    panel = Path(release.check_task(job)["panel"])
    (panel / "maps").mkdir()
    for i in (0, 2):
        shutil.copyfile(full / f"maps/r{i}.npz", panel / f"maps/r{i}.npz")
    d = protocol.Dataset(panel)
    # A CPU diagnostic is never a valid production checkpoint.
    path = job / "diagnostic"
    protocol.fit(d, "N", 71, path, device="cpu", limit=1, check=True)
    state = protocol.fit(d, "N", 71, path, device="cpu", limit=2, check=True)
    assert state["epoch"] == 2 and state["done"] == "cap"
    assert np.load(path / "predictions.npz")["values"].shape == (2, 6)
    with pytest.raises(ValueError, match="drift"):
        verify(job, path)

    # Exercise production replay with a fixture that supplies the selected weights.
    def checkpoint(panel, kind, seed, folder):
        return state, latest(folder)

    monkeypatch.setattr("atlus.simulation.c1_evaluation.selected", checkpoint)
    verify(job, path)
    metrics = verified(job)["metrics"]
    assert metrics["mixed"]["rows"] == 4
    assert metrics["synthetic"]["rows"] == metrics["real"]["rows"] == 2
    (job / "assessment.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verified(job)
