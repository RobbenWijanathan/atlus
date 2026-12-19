"""Check the portable archive independently, using only Python's standard library."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import sys
import zipfile


def close(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError((x, y))


def inspect(path):
    owners = {}
    summary = {}
    with zipfile.ZipFile(path) as z:
        if len(set(z.namelist())) != len(z.namelist()) or z.testzip():
            raise ValueError("Duplicate entry or CRC failure")
        for split in ("train", "validation"):

            def read(name):
                return list(
                    csv.DictReader(io.StringIO(z.read(split + "/" + name + ".csv").decode()))
                )

            pairs, local, inputs, labels = map(read, ("pairs", "local", "inputs", "labels"))
            features = {x["key"]: x for x in inputs}
            y = {x["key"]: x for x in labels}
            if (
                len(features) != len(inputs)
                or len(y) != len(labels)
                or set(features) != set(y)
                or len(inputs) != 2 * len(pairs)
                or len(local) != 16 * len(pairs)
                or len({x["pair"] for x in pairs}) != len(pairs)
            ):
                raise ValueError("Broken cardinality")
            origins = defaultdict(list)
            for x in local:
                origins[x["pair"]].append(x)
            for key in ("graph", "controls"):
                for ref in {r[key] for r in inputs}:
                    obj = json.loads(
                        z.read(
                            f"{split}/{key}s/{ref}.json"
                            if key == "graph"
                            else f"{split}/controls/{ref}.json"
                        )
                    )
                    if key == "graph" and (
                        obj["digest"] != ref or owners.setdefault(ref, split) != split
                    ):
                        raise ValueError("Leaked or invalid drawing")
            weights = Counter()
            keys = set()
            trips = cases = 0
            for p in pairs:
                a, b = p["parent"], p["child"]
                if (
                    p["split"] != split
                    or owners.setdefault(p["base"], split) != split
                    or a == b
                    or a in keys
                    or b in keys
                    or float(p["weight"]) <= 0
                ):
                    raise ValueError("Leaked base or repeated input")
                keys.update((a, b))
                weights[p["base"]] += float(p["weight"])
                for k in ("workload", "offered", "km", "radius"):
                    if features[a][k] != features[b][k]:
                        raise ValueError("Different request domains")
                n = int(p["banks"]) * int(p["offered"])
                cases += 2 * int(p["banks"])
                trips += 2 * n
                for k in (a, b):
                    close(y[k]["banks"], p["banks"])
                    close(features[k]["offered"], p["offered"])
                    close(
                        sum(
                            float(y[k][j])
                            for j in (
                                "arrived",
                                "unfinished",
                                "not_inserted",
                                "unsnappable",
                                "no_path",
                                "coincident",
                            )
                        ),
                        p["offered"],
                    )
                close(float(y[b]["points"]) - float(y[a]["points"]), p["delta"])
                close(float(p["gain"]) - float(p["harm"]), p["delta"])
                cells = origins[p["pair"]]
                if sorted(int(x["cell"]) for x in cells) != list(range(16)):
                    raise ValueError("Spatial support")
                close(sum(int(c["count"]) for c in cells), n)
                for c in cells:
                    m = int(c["count"])
                    if (m == 0) != (c["delta"] == "") or m < 0:
                        raise ValueError("Empty cell mask")
                    change = float(c["child_sum"]) - float(c["parent_sum"])
                    close(change, float(c["gain_sum"]) - float(c["harm_sum"]))
                    close(change, m * float(c["delta"] or 0))
                for col, expected in [
                    ("parent", y[a]["points"]),
                    ("child", y[b]["points"]),
                    ("gain", p["gain"]),
                    ("harm", p["harm"]),
                ]:
                    close(sum(float(c[col + "_sum"]) for c in cells) / n, expected)
            for weight in weights.values():
                close(weight, 1 / len(weights))
            summary[split] = dict(
                bases=len(weights),
                groups=len(set(x["group"] for x in pairs)),
                drawings=len(set(x["graph"] for x in inputs)),
                inputs=len(inputs),
                pairs=len(pairs),
                cells=len(local),
                empty=sum(x["count"] == "0" for x in local),
                runs=cases,
                trips=trips,
            )
    with Path(path).open("rb") as f:
        summary["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return summary


if __name__ == "__main__":
    print(json.dumps(inspect(sys.argv[1]), indent=2))
