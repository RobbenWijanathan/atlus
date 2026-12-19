"""Create a verified epoch-zero warm start for a larger release in the same experiment."""

import json
from pathlib import Path
import torch
from .c1_train import signature, latest, sha, Network


def validate_extension(previous, current):
    for key in ("protocol", "track", "weighting", "source_weights"):
        if previous.get(key) != current.get(key):
            raise ValueError("Changed training policy: " + key)
    if "protocol" in previous:
        from .c1_protocol import validate

        validate(previous)
        validate(current)
    if "anchor" in previous or "anchor" in current:
        a, b = (doc.get("anchor", {}) for doc in (previous, current))
        if (
            not a
            or not b
            or any(a.get(k) != b.get(k) for k in ("implementation", "recipe"))
            or any(b["values"].get(i) != v for i, v in a["values"].items())
        ):
            raise ValueError("Changed routing recipe or prior")
    if previous["adapter"] != current["adapter"]:
        raise ValueError("Feature definition changed")
    if previous.get("arm", "mixed") != current.get("arm", "mixed"):
        raise ValueError("Training source changed")
    rows = {r["id"]: r for r in current["records"]}
    if len(rows) != len(current["records"]):
        raise ValueError("Repeated drawing")
    for before in previous["records"]:
        after = rows.get(before["id"])
        if not after or any(before[k] != after[k] for k in before if k != "targets"):
            raise ValueError("Old drawing missing or reassigned")
        if not all(t in after["targets"] for t in before["targets"]):
            raise ValueError("Changed historical label")
    count = lambda doc: sum(len(x["targets"]) for x in doc["records"] if x["split"] == "train")
    if count(current) <= count(previous):
        raise ValueError("No new training observations")


def initialize(previous, panel, src, dest, kind, seed=71, *, audit_intervention=False):
    previous, panel, src, dest = map(Path, (previous, panel, src, dest))
    before, after = [json.loads((p / "panel.json").read_bytes()) for p in (previous, panel)]
    if audit_intervention:
        if "protocol" in before or "protocol" in after:
            raise ValueError("Historical interventions cannot alter production policy")
        after = {k: v for k, v in after.items() if k not in ("anchor", "source_weights")}
    validate_extension(before, after)
    parent = latest(src)
    if not parent:
        raise ValueError("Missing parent checkpoint")
    state = torch.load(parent, map_location="cpu", weights_only=True)
    if state["signature"] != signature(previous, kind, seed) + [False] or not state["done"]:
        raise ValueError("Unverified parent fit")
    sig = signature(panel, kind, seed) + [False]
    lineage = dict(
        parent=sha(parent),
        selected=state["selected"],
        panel=sha(previous / "panel.json"),
        policy="selected weights, new AdamW moments and schedule, cumulative training",
    )
    dest.mkdir(parents=True, exist_ok=True)
    last = latest(dest)
    if last:
        existing = torch.load(last, map_location="cpu", weights_only=True)
        if existing["signature"] != sig or existing.get("lineage") != lineage:
            raise ValueError("Conflicting continuation")
        return last
    if "protocol" in after:
        from .c1_protocol import network

        net = network(kind)
    else:
        net = Network(kind)
    net.load_state_dict(state["weights"])
    opt = torch.optim.AdamW(
        [
            dict(
                params=[p for p in net.parameters() if (p.ndim > 1) == decay],
                weight_decay=0.01 if decay else 0.0,
            )
            for decay in (False, True)
        ],
        lr=0.001,
    )
    new = dict(
        signature=sig,
        epoch=0,
        curve=[],
        best=float("inf"),
        selected=0,
        done="",
        lineage=lineage,
        model=net.state_dict(),
        optimizer=opt.state_dict(),
    )
    tmp = dest / "initial.tmp"
    torch.save(new, tmp)
    path = dest / f"00000-{sha(tmp)}.pt"
    tmp.replace(path)
    return path
