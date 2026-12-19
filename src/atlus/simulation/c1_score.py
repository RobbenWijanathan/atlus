"""Export the selected weights. Score a compiled drawing and request domain without labels."""

import argparse
from pathlib import Path
import shutil
import numpy as np
import torch
from .c1_adapter import features, PATTERNS
from .c1_net import pack
from .c1_protocol import context, network, specification
from .c1_routing import estimate, recipe
from .c1_train import sha


def adapter():
    return sha(Path(__file__).with_name("c1_adapter.py"))[:16]


def export(folder):
    from .c1_evaluation import verified, selected
    from .c1_release import read, pin

    result = verified(folder)
    job = read(folder / "task.json")
    panel = Path(job["panel"])
    doc = read(panel / "panel.json")
    kind = job["kind"]
    if doc["adapter"] != adapter() or (doc["track"] == "promoted" and doc["milestone"] < 200):
        raise ValueError("Incompatible adapter or warm-up only")
    dest = folder / "inference"
    dest.mkdir(exist_ok=True)
    src = Path(result["model"]["weights"])
    out = dest / ("tree.cbm" if kind == "T" else "weights.pt")
    manifest = dest / "model.json"
    if manifest.exists():
        if read(manifest)["task"] != result["task"]:
            raise ValueError("Wrong scoring bundle")
        Scorer(dest)
        return dest
    if kind == "T":
        shutil.copyfile(src, out)
    else:
        state, file = selected(panel, kind, job["seed"], src.parent)
        if file != src:
            raise ValueError("Checkpoint changed")
        torch.save(state["weights"], out)
    pin(
        manifest,
        dict(
            kind=kind,
            file=out.name,
            digest=sha(out),
            adapter=adapter(),
            routing=recipe(),
            protocol=specification(),
            patterns=list(PATTERNS),
            task=result["task"],
        ),
    )
    return dest


def prepare(graph, domain, pattern, offered):
    """Build one immutable scenario input shared across source arms and families."""
    loads = np.asarray(offered, dtype=float)
    if (
        loads.ndim != 1
        or not loads.size
        or not np.isfinite(loads).all()
        or np.any(loads <= 0)
        or pattern not in PATTERNS
    ):
        raise ValueError("Invalid workload or pattern")
    x = np.asarray([context(domain.km2, n, PATTERNS.index(pattern)) for n in loads])
    f = features(graph, domain)
    base = torch.tensor([estimate(graph, domain, pattern)], dtype=torch.float32) / 100
    return x, f, base


class Scorer:
    def __init__(self, folder):
        import json

        folder = Path(folder)
        spec = json.loads((folder / "model.json").read_bytes())
        self.kind = spec["kind"]
        path = folder / ("tree.cbm" if self.kind == "T" else "weights.pt")
        if (
            spec["protocol"] != specification()
            or spec["adapter"] != adapter()
            or spec["patterns"] != list(PATTERNS)
            or spec["routing"] != recipe()
            or spec["file"] != path.name
            or sha(path) != spec["digest"]
        ):
            raise ValueError("Incompatible scoring bundle")
        if self.kind == "T":
            from catboost import CatBoostRegressor

            self.model = CatBoostRegressor().load_model(str(path))
        else:
            self.model = network(self.kind).eval()
            self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def predict(self, graph, domain, pattern, offered):
        """One row [service, completion] in points per requested positive workload."""
        return self.predict_prepared(*prepare(graph, domain, pattern, offered))

    @torch.inference_mode()
    def predict_prepared(self, x, f, base):
        if self.kind == "T":
            from .c1_evaluation import tree_predict

            geom = np.tile(f["geometry"], (len(x), 1))
            z = tree_predict(self.model, np.column_stack([x, geom]), base.numpy() * 100)
        else:
            m = (
                {"geometry": torch.from_numpy(f["geometry"])[None]}
                if self.kind == "N"
                else pack([f], self.kind, "cpu")
            )
            m["base"] = base
            z = (
                100
                * self.model(
                    m, torch.from_numpy(x).float(), torch.zeros(len(x), dtype=torch.long)
                ).numpy()
            )
        if not np.isfinite(z).all() or np.any(z[:, 0] > z[:, 1]) or np.any((z < 0) | (z > 100)):
            raise ValueError("Invalid score")
        return z


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Export verified C1 models for drawing-only scoring")
    cli.add_argument("folders", type=Path, nargs="+")
    for folder in cli.parse_args().folders:
        print(export(folder))
