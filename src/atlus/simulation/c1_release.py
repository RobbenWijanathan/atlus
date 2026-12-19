"""Freeze exactly one shared development panel per milestone; never export sealed labels."""

import json
from pathlib import Path
from .c1_adapter import BASE, ROOT, build, inputs, PATTERNS
from .c1_graphs import save, d
from .c1_routing import calculate, recipe
from .c1_protocol import specification, validate, ARMS, source
from .c1_watch import MILESTONES

HOME = BASE / "restored"


def read(path):
    return json.loads(path.read_bytes())


def pin(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != obj:
            raise ValueError("Immutable release changed: " + str(path))
    else:
        save(path, obj)


def guard(n):
    if n not in MILESTONES:
        raise ValueError(n)
    if any((BASE / f"fit-{v}" / "PAUSE").exists() for v in MILESTONES if v <= n):
        raise RuntimeError("ANN milestone paused before dispatch")


def release(n, track="promoted", weighting="group"):
    guard(n)
    from .c1_campaign import choose

    root = HOME / f"fit-{n}"
    root.mkdir(exist_ok=True, parents=True)
    if n <= 200:
        base = read(BASE / f"fit-{n}" / "assignment.json")
        panel = Path(base["panel"])
        if d.sha(panel / "panel.json") != base["digest"]:
            raise ValueError("Historical panel changed")
        snapshot = Path(base["snapshot"])
        pin(
            root / "snapshot.json",
            dict(snapshot=str(snapshot), sha=d.sha(snapshot / "manifest.json")),
        )
    else:
        snapshot = choose(n, root)
        panel = build(snapshot)
    doc = read(panel / "panel.json")
    raw, eligible = inputs(snapshot)
    if (
        eligible < n
        or doc["snapshot"] != d.sha(snapshot / "manifest.json")
        or doc["adapter"] != d.sha(Path(__file__).with_name("c1_adapter.py"))[:16]
    ):
        raise ValueError("Snapshot or feature mismatch")
    for (row, targets), r in zip(raw, doc["records"], strict=True):
        if (
            any(row[k] != r[k] for k in ("id", "kind", "group", "area", "split", "band"))
            or PATTERNS[r["pattern"]] != row["pattern"]
            or targets != r["targets"]
        ):
            raise ValueError("Unmatched target or input")
    dest = panel.with_name(panel.name + f"-restored-{n}-{track}-{weighting}")
    contract = specification()
    values = calculate([row for row, _ in raw])
    doc.update(
        protocol=contract,
        track=track,
        weighting=weighting,
        arm="mixed",
        milestone=n,
        anchor=dict(implementation=contract["files"]["c1_anchor"], recipe=recipe(), values=values),
    )
    validate(doc)
    pin(dest / "panel.json", doc)
    return dest


def arm_panel(full, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "mixed":
        return full
    from .c1_domains import subset

    return subset(full, arm)


def location(n, track, weighting, arm, kind, seed):
    return HOME / f"fit-{n}" / track / weighting / arm / f"{kind}-{seed}"


def matrix(full, kinds, arms, seed):
    doc = read(full / "panel.json")
    validate(doc)
    matrix = {}
    for arm in arms:
        panel = arm_panel(full, arm)
        rows = read(panel / "panel.json")["records"]
        for kind in kinds:
            folder = location(doc["milestone"], doc["track"], doc["weighting"], arm, kind, seed)
            task = dict(
                kind=kind,
                arm=arm,
                seed=seed,
                panel=str(panel),
                evaluation=str(full),
                panel_sha=d.sha(panel / "panel.json"),
                evaluation_sha=d.sha(full / "panel.json"),
                train=sum(r["split"] == "train" for r in rows),
                selection=sum(r["split"] == "validation" for r in rows),
                assessment=sum(r["split"] == "validation" for r in doc["records"]),
            )
            pin(folder / "task.json", task)
            matrix[arm, kind] = folder
    return matrix


def check_task(folder):
    job = read(folder / "task.json")
    version = recipe()
    docs = {}
    for k in ("panel", "evaluation"):
        file = Path(job[k]) / "panel.json"
        if d.sha(file) != job[k + "_sha"]:
            raise ValueError("Release digest changed")
        doc = read(file)
        validate(doc)
        docs[k] = doc
        if doc["anchor"]["recipe"] != version:
            raise ValueError("Routing code changed")
        if doc["arm"] != (job["arm"] if k == "panel" else "mixed"):
            raise ValueError("Training or evaluation source changed")
    full = docs["evaluation"]
    arm = job["arm"]
    rows = [r for r in full["records"] if arm in ("mixed", source(r))]
    offsets = {r["id"]: full["anchor"]["values"][r["id"]] for r in rows}
    expected = dict(full, arm=arm, records=rows, anchor=dict(full["anchor"], values=offsets))
    if (
        docs["panel"] != expected
        or job["train"] != sum(r["split"] == "train" for r in rows)
        or job["selection"] != sum(r["split"] == "validation" for r in rows)
        or job["assessment"] != sum(r["split"] == "validation" for r in full["records"])
    ):
        raise ValueError("Arm differs from frozen common panel")
    return job
