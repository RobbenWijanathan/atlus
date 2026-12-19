"""Offline numerical checks on development inputs only. No fitted weights saved."""

import json
from pathlib import Path

import numpy as np
import torch

from .ann_v2_bundle import dump, sha
from .ann_v2_fast import combine, forward, move
from .ann_v2_models import Predictor, statistics
from .ann_v2_r3_audit import DATA, development
from .ann_v2_r3_inputs import batch, policies
from .ann_v2_r3_models import Graph, Vision, predict_map
from .plan_inbound_v2 import REPORT, read


def vector(model, grad=False):
    return torch.cat([(p.grad if grad else p.detach()).flatten() for p in model.parameters()])


def check(cls, folders, expected):
    items = [list(policies(folder, cls.encoder)) for folder in folders]
    examples = [items[0][0], items[-1][-1]]
    stats = statistics(x for row in items for x in row)
    ref = Predictor("road" if cls is Graph else "cnn", stats)
    out = {}

    def run(step):
        torch.manual_seed(71)
        model = cls(stats)
        start = vector(model)
        assert len(start) == expected
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
        parts = []
        target = torch.linspace(0.15, 0.85, 8).view(1, 4, 2)
        for i in range(0, 2, step):
            y = model(batch(examples[i : i + step], cls.encoder))
            parts.append(y.detach())
            ((y - target).square() * torch.tensor([1.0, 0.1])).sum().div(8).backward()
        gradients = vector(model, True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return torch.cat(parts), gradients, vector(model) - start, model

    a, b, c, _ = run(1)
    x, y, z, model = run(2)
    out["prediction_max"] = (a - x).abs().max().item()
    for key, s, t in [("gradient", b, y), ("update", c, z)]:
        out[key + "_relative"] = ((s - t).norm() / s.norm().clamp_min(1e-9)).item()
    with torch.inference_mode():
        predictions = predict_map(model, items[-1], 2)
        reload = cls(stats)
        reload.load_state_dict(model.state_dict())
        repeated = predict_map(reload, items[-1], 1)
        assert predictions.shape == (8, 4, 2) and torch.isfinite(predictions).all()
        out["reloaded_max"] = (predictions - repeated).abs().max().item()
        model.context.enabled = False
        if cls is Graph:
            model.use_od = False
        weights = model.state_dict()
        ref.load_state_dict({k: weights[k] for k in ref.state_dict()})
        baseline = forward(ref, move(combine(examples, ref.kind), "cpu"))[0]
        out["r1_max"] = (baseline - model(batch(examples, cls.encoder))).abs().max().item()
    out["parameters"] = expected
    out["passed"] = all(
        val <= (0.001 if key.endswith("relative") else 0.00002)
        for key, val in out.items()
        if key != "parameters"
    )
    return out


def main():
    torch.set_num_threads(1)
    rows = development()
    sizes = {r["city"]: int(r["arcs"]) for r in read(REPORT / "ann_v2_r3_roads.csv")}
    ordered = sorted(rows, key=lambda r: sizes[r["city"]])
    chosen = [ordered[0], ordered[len(rows) // 2], ordered[-1]]
    for r in chosen:
        if sha(DATA / r["city"] / "x.npz") != r["x"]:
            raise ValueError("Changed input")
    spec = json.loads((REPORT / "ann_v2_r3_design.json").read_bytes())
    report = dict(
        torch=str(torch.__version__),
        device="cpu",
        seed=71,
        fixtures={r["city"]: sizes[r["city"]] for r in chosen},
    )
    for cls in (Vision, Graph):
        result = check(
            cls,
            [DATA / r["city"] for r in chosen],
            spec["candidates"][cls.encoder]["expected_parameters"],
        )
        report[cls.encoder] = result
        print(cls.encoder, result, flush=True)
    if not all(report[k]["passed"] for k in ("vision", "graph")):
        raise ValueError("R3 numerical parity failed")
    dump(REPORT / "ann_v2_r3_verification.json", report)


def coverage():
    """Check every development input and quantify edits without inspecting traffic outcomes."""
    from .ann_v2_bundle import open_bundle
    from .geometry import table
    from .graph_v2 import from_catalog

    records = open_bundle(DATA)
    if records != development():
        raise ValueError("Development membership changed")
    cities = read(REPORT / "ann_v2_r3_cities.csv")
    source = {r["city_id"]: r for r in read(Path("dataset/processed/city_manifest.csv"))}
    exposure = []
    for record in records:
        city = record["city"]
        folder = DATA / city
        for kind in ("vision", "graph"):
            count = 0
            for x in policies(folder, kind):
                if x["summary"].shape != (134,) or not np.isfinite(x["summary"]).all():
                    raise ValueError("Invalid summary " + city)
                if kind == "graph" and not np.isclose(len(x["od"]) / 4096, x["context"][0, 6]):
                    raise ValueError("Demand mass mismatch " + city)
                if kind == "vision" and not np.isfinite(x["values"]).all():
                    raise ValueError("Nonfinite raster " + city)
                count += 1
            if count != 8:
                raise ValueError("Missing policies " + city)
        cases = [r for r in cities if r["city"] == city and r["edit"] != "parent" and r["road"]]
        if not cases:
            continue
        graph = from_catalog(source[city])
        if graph.digest != record["graph"]:
            raise ValueError("Graph mismatch " + city)
        with np.load(folder / "x.npz") as f:
            for r in cases:
                i = int(r["road"])
                road = graph.roads[i]

                def visits(code):
                    return round(f[code + "road"][list(road.arcs), -1].sum() * 4096 / 4000)

                a, b = visits("PFA"), visits("PFR")
                exposure.append(
                    dict(
                        city=city,
                        edit=r["edit"],
                        canonical_road=i,
                        accessible=int(road.access),
                        length_m=round(road.length, 2),
                        unrestricted_visits=a,
                        restricted_visits=b,
                        no_visits=int(max(a, b) == 0),
                    )
                )
    if len(exposure) != sum(bool(r["road"]) for r in cities):
        raise ValueError("Unmatched edits")
    for kind in ("city", "synthetic"):
        rows = read(REPORT / f"ann_v2_r3_{kind}_cases.csv")
        lookup = {r["case"]: r for r in rows}
        if len(lookup) != len(rows) or not rows:
            raise ValueError("Empty or duplicate cases")
        for row in rows:
            parent = lookup[row["parent_case"]]
            if any(
                row[k] != parent[k]
                for k in ("fold", "bank", "policy", "bank_sha256", "driver", "population", "parent")
            ):
                raise ValueError("Unpaired case " + row["case"])
        print(kind, len(rows), "paired case identities checked", flush=True)
    table(REPORT / "ann_v2_r3_edit_exposure.csv", exposure)
    print(len(records) * 8, "inputs per encoder;", len(exposure), "registered edits checked")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--coverage", action="store_true")
    if cli.parse_args().coverage:
        coverage()
    else:
        main()
