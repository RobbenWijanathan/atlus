"""Inference entry point. No training panel, city identifier or simulator required."""

import json
import time
from pathlib import Path
import networkx as nx
import numpy as np
from .graph_v2 import Drawing, Link, Frame, compile_graph
from .r4_infrastructure import scenarios, edit_scenario
from .r4_3c_controls import settings
from .r4p5_features import features
from .r4b_features import compile_inputs
from .r4p5_data import ROOT, decode, sha

GPU = Path("dataset/outputs/colab-v2/r4p5/returned")


def graph(obj, km):
    if km not in (2.5, 5.0, 10.0, 20.0):
        raise ValueError("Unsupported physical width")
    links = tuple(Link(**x) for x in obj["links"])
    if not links:
        raise ValueError("Empty drawing")
    drawing = Drawing(
        links,
        tuple(obj.get("nodes", [])),
        tuple(obj.get("protected", [])),
        tuple(tuple(x) for x in obj.get("forbidden", [])),
    )
    g = compile_graph(drawing, Frame(half_m=km * 500))
    if not 0 < len(g.arcs) <= 7592:
        raise ValueError("Outside supported arc count")
    net = nx.DiGraph((a.u, a.v) for a in g.arcs)
    if len(net) != len(g.nodes) or not nx.is_strongly_connected(net):
        raise ValueError("Unsupported disconnected drawing")
    return g


def inputs(scenario, km, tier):
    c = settings(scenario.policy)
    g = scenario.graph
    a = features(g, c, km)
    if tier == "B":
        _, b = next(compile_inputs(g, c, km, "inbound", 500, [dict(key="ref", offered=2000)]))
        x = b["common"].astype("f")
        offset = x[[0, 2]]
    else:
        x = a["table"].astype("f")
        offset = np.zeros(2)
    return x[None], offset[None], a


def resolve(record, km):
    """Keep the same baseline infrastructure when reversing an ordered comparison."""
    original = graph(record["original"], km)
    if "edited" not in record:
        return next(scenarios(original)), None
    edited = graph(record["edited"], km)
    reference = record.get("control_reference")
    if reference == "original":
        s = next(scenarios(original))
        return s, edit_scenario(s, edited)
    if reference == "edited":
        s = next(scenarios(edited))
        return edit_scenario(s, original), s
    if reference == "independent":
        return next(scenarios(original)), next(scenarios(edited))
    raise ValueError("Paired drawings require control_reference = original, edited or independent")


def load(folder, key):
    from .r4p5_models import Model

    tier, kind = key
    hist = json.loads((folder / "history.json").read_bytes())
    if kind == "T":
        from catboost import CatBoostRegressor

        path = folder / "tree.cbm"
        if sha(path) != hist["model"]:
            raise ValueError("Tree digest")
        return CatBoostRegressor().load_model(str(path)), hist["signature"]
    import torch

    for path in sorted(folder.glob("*.pt"), reverse=True):
        if sha(path) != path.stem.split("-")[-1]:
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)["state"]
        if (
            state["signature"] != hist["signature"]
            or state["best"] != hist["best"]
            or not state["done"]
        ):
            continue
        model = Model(kind, tier, np.zeros((2, 144 if tier == "A" else 272), dtype="f"))
        model.load_state_dict(state["best_weights"])
        return model.eval(), state["signature"][0]
    raise IOError("No complete verified fit")


def raw_prediction(model, key, x, a):
    if key[1] == "T":
        return model.predict(x)
    import torch
    from .r4p5_models import pack

    with torch.no_grad():
        return model(torch.tensor(x), pack([a], key[1], "cpu")).mean(1).numpy()


class Scorer:
    def __init__(self, key, seeds=(71, 173), fold=0):
        if key not in {t + k for t in "AB" for k in "TNCG"}:
            raise ValueError("Unknown model")
        base = ROOT / "fits" if key[1] == "T" else GPU
        self.key = key
        self.folders = [base / f"{key}{fold}-{s}" for s in seeds]
        items = [load(path, key) for path in self.folders]
        if len(set(sig for _, sig in items)) != 1:
            raise ValueError("Mismatched panel")
        self.models = [m for m, _ in items]

    def predict(self, scenario, km):
        x, b, a = inputs(scenario, km, self.key[0])
        out = np.mean([raw_prediction(m, self.key, x, a) for m in self.models], axis=0)
        return decode(out, b, np.ones(1))[0] * 100

    def score(self, record):
        start = time.perf_counter()
        km = float(record["width_km"])
        out = dict(
            model=self.key,
            fits=[x.name for x in self.folders],
            loads=[125, 2000],
            columns=["service", "completion_pct"],
            scope="experimental PFA inbound district or synthetic profile",
        )
        try:
            s, t = resolve(record, km)
            if s.rule != "PFA":
                raise ValueError("Unknown control setting")
            parent = self.predict(s, km)
            out["original"] = parent.tolist()
            out["original_scenario"] = s.key
            if t is not None:
                out.update(control_reference=record["control_reference"], edited_scenario=t.key)
                child = self.predict(t, km)
                delta = child - parent
                out.update(
                    edited=child.tolist(),
                    change=delta.tolist(),
                    completion_warning=bool(np.any(delta[:, 1] < -2)),
                )
        except ValueError as e:
            return dict(supported=False, reason=str(e))
        return dict(**out, supported=True, seconds=time.perf_counter() - start)


if __name__ == "__main__":
    import argparse

    arg = argparse.ArgumentParser()
    arg.add_argument("drawing", type=Path)
    arg.add_argument("--model", required=True)
    arg.add_argument("--seeds", nargs="+", type=int, default=[71, 173])
    args = arg.parse_args()
    print(
        json.dumps(
            Scorer(args.model, args.seeds).score(json.loads(args.drawing.read_bytes())), indent=2
        )
    )
