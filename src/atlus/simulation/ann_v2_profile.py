"""Select verified maps for cost profiling only. No holdout predictions or training fits."""

from pathlib import Path
import base64
import hashlib
import io
import json

import numpy as np

from .ann_v2_bundle import PROTOCOL, features, check_labels, average, sha
from .ann_v2_models import summarize

FOLDER = Path("dataset/outputs/colab-v2/profile")
CACHE = Path("dataset/outputs/simulation/catalog/ann_inbound_v2")
CASES = [
    ("median", "atlanta__ga__united_states", 2136),
    ("largest", "new_york__ny__united_states", 5409),
]


def collect():
    data = {}
    for name, city, n in CASES:
        folder = CACHE / city
        if not (folder / "meta.json").is_file():
            folder = FOLDER / "maps" / city
        meta = json.loads((folder / "meta.json").read_bytes())
        if (
            meta["protocol"] != PROTOCOL
            or meta["role"] != "development"
            or meta["city"] != city
            or any(sha(folder / (k + ".npz")) != meta[k] for k in ("x", "y"))
        ):
            raise ValueError("Unverified inputs")
        batch = list(features(folder))
        x = batch[0]
        if len(x["road"]) != n or len(x["route"]) != 4096:
            raise ValueError("Different profile fixture")
        for key in (
            "road",
            "turn",
            "movement",
            "ends",
            "conflicts",
            "paths",
            "path_ptr",
            "route",
            "context",
        ):
            data[name + key] = x[key]
        data[name + "nodes"] = len(x["xy"])
        data[name + "agg_features"] = np.mean([summarize(b) for b in batch], axis=0)
        with np.load(folder / "y.npz") as y:
            check_labels(y["labels"], meta["panel"])
            target = average(y["labels"]).astype("f")
            data[name + "overall"] = target.mean(0)
            data[name + "label"] = target[0]
            data[name + "halt"] = y["halted"][0]
        print(name, len(x["road"]), len(x["paths"]), flush=True)
    return data


def build():
    buf = io.BytesIO()
    np.savez_compressed(buf, **collect())
    blob = buf.getvalue()
    models = Path(__file__).with_name("ann_v2_models.py").read_text(encoding="utf8")
    runner = Path(__file__).with_name("ann_v2_profile_gpu.py").read_text(encoding="utf8")
    sha256 = hashlib.sha256(blob).hexdigest()
    source = (
        models
        + "\n"
        + runner
        + "\nimport base64\n"
        + "payload=base64.b64decode("
        + repr(base64.b64encode(blob))
        + ")\n"
        + f'if hashlib.sha256(payload).hexdigest()!={sha256!r}: raise ValueError("Transfer mismatch")\n'
        + "main(payload)\n"
    )
    compile(source, "profile.py", "exec")
    dest = FOLDER / "transfer"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "profile.py").write_bytes(source.encode())
    print(sha256, len(source))


if __name__ == "__main__":
    build()
