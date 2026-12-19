"""Build portable split-separated ANN targets from the audited R4 ledgers."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from operator import itemgetter
from pathlib import Path
from statistics import mean, stdev
import csv
import io
import json
import math
import zipfile
import numpy as np
from .r4_3f import REPORT, ROOT, version, registry, folder, verify, read, sha, table, dump, digest
from .r4_3d_release import FIELDS, OUTCOMES, STATES
from .r4_score import utility
from . import r4_3f_radius as revised

REQUEST = ("id", "stratum", "distance", "scheduled", "speed_factor", "x0", "y0", "x1", "y1")
SPLITS = ("train", "validation")
BUNDLE = ROOT / "r4_3f_dataset.zip"


def inputs():
    """Use the prior eligibility lists as allowlists. No promotion of reviewed cases."""
    for phase in ("3d", "3e"):
        prefix = "r4_" + phase + "_"
        manifest = json.loads((REPORT / (prefix + "manifest.json")).read_bytes())
        for name, h in manifest["files"].items():
            if sha(REPORT / name) != h:
                raise ValueError(("Source drift", name))
        index = {r["group"]: r for r in read(REPORT / (prefix + "index.csv"))}
        coverage = (
            index
            if phase == "3e"
            else {r["group"]: r for r in read(REPORT / (prefix + "coverage.csv"))}
        )
        for split in SPLITS:
            groups = defaultdict(list)
            for r in read(REPORT / (prefix + split + ".csv")):
                groups[r["group"]].extend((r["parent"], r["child"]))
            for i, keys in groups.items():
                x = coverage[i]
                if x["category"] != split or x["split"] != split:
                    raise ValueError("Ineligible split")
                f = Path(index[i]["folder"])
                if sha(f / "verified.json") != index[i]["marker"]:
                    raise ValueError("Marker drift")
                yield phase, x, f, keys
    rows = registry()
    if rows != [
        {k: (type(v)(x[k])) for k, v in r.items()}
        for r, x in zip(rows, read(REPORT / "r4_3f_design.csv"), strict=True)
    ]:
        raise ValueError("Registration mismatch")
    for r in rows:
        cases = verify(r)
        f = folder(r)
        if r["family"] == "triangular":
            cases = revised.checked(r)
            f = revised.location(r)
        category = (
            "review" if any(int(x["runtime"]) + int(x["warnings"]) for x in cases) else r["split"]
        )
        yield "3f", dict(r, category=category), f, [x["key"] for x in cases]


def read_bank(f, x):
    path = f / (x["key"] + ".zip")
    if sha(path) != x["archive"]:
        raise ValueError("Archive drift")
    with zipfile.ZipFile(path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))
        result = json.loads(z.read("result.json"))
    n = int(x["offered"])
    if (
        len(rows) != n
        or any(int(r["id"]) != i for i, r in enumerate(rows))
        or any(str(result[k]) != x[k] for k in (*FIELDS, "seed", "protocol"))
        or Counter(r["status"] for r in rows) != Counter({k: int(x[k]) for k in STATES})
        or result["warnings"]
        or int(x["warnings"])
    ):
        raise ValueError("Ledger identity")
    u = np.asarray([float(r["u4"]) for r in rows])
    recalculated = [
        utility(
            float(r["distance"]),
            float(r["arrival"])
            - float(r["scheduled"])
            + 0.72 * (float(r["walk_start"]) + float(r["walk_end"])),
        )
        if r["status"] == "arrived"
        else 0.0
        for r in rows
    ]
    np.testing.assert_allclose(u, recalculated, rtol=0, atol=1e-8)
    if not np.all((0 <= u) & (u <= 100)) or not math.isclose(
        u.mean(), float(x["points"]), abs_tol=1e-8
    ):
        raise ValueError("Service mismatch")
    return [itemgetter(*REQUEST)(r) for r in rows], u


def local_targets(a, b, km):
    requests, u = a
    if requests != b[0]:
        raise ValueError("Unpaired requests")
    v = b[1]
    xy = np.array([r[5:7] for r in requests], dtype=float) / (km * 1000) + 0.5
    if not np.all((xy >= 0) & (xy <= 1)):
        raise ValueError("Outside square")
    ix, iy = np.minimum(3, (4 * xy).astype(int)).T
    cell = ix + 4 * iy
    data = np.array(
        [
            np.bincount(cell, weights=w, minlength=16)
            for w in (None, u, v, np.maximum(v - u, 0), np.maximum(u - v, 0))
        ]
    ).T
    if not np.allclose(data[:, 2] - data[:, 1], data[:, 3] - data[:, 4], rtol=0, atol=1e-7):
        raise ValueError("Local reconstruction error")
    return data


def process(task):
    phase, r, f, keys = task
    marker = json.loads((f / "verified.json").read_bytes())
    for name in ("graphs.json", "controls.json", "cases.csv"):
        if sha(f / name) != marker["files"][name]:
            raise ValueError("Group file drift")
    cases = read(f / "cases.csv")
    if Counter(keys) != Counter(x["key"] for x in cases) or len(set(keys)) != len(keys):
        raise ValueError("Case membership")
    if r["category"] == "review":
        return [], [], [], []
    group = phase + "-" + str(r["group"])
    base = phase + "-" + str(r.get("base", r["group"]))
    info = dict(
        group=group, base=base, split=r["split"], phase=phase, family=r["family"], edit=r["edit"]
    )
    by_key = defaultdict(dict)
    for x in cases:
        rule = x.get("rule", "PFA")
        if marker.get("archives", marker["files"])[x["key"] + ".zip"] != x["archive"]:
            raise ValueError("Unpinned case")
        by_key[x["workload"], x["offered"], rule][x["seed"], x["role"]] = x
    inputs, labels, pairs, cells = [], [], [], []
    for (workload, n, rule), mapping in by_key.items():
        seeds = sorted({s for s, role in mapping})
        rows = [[mapping[s, role] for s in seeds] for role in ("parent", "child")]
        ids = []
        for side in rows:
            attrs = {k: side[0][k] for k in FIELDS if k != "key"}
            if any(x[k] != v for x in side for k, v in attrs.items()):
                raise ValueError("Graph or controls differ between repeats")
            key = digest(attrs)
            ids.append(key)
            inputs.append(dict(key=key, **attrs))
            labels.append(
                dict(
                    key=key,
                    banks=len(seeds),
                    se=error([float(x["points"]) for x in side]),
                    **{k: mean(float(x[k]) for x in side) for k in OUTCOMES},
                )
            )
        arrays, deltas = [], []
        for a, b in zip(*rows, strict=True):
            if a["km"] != b["km"] or a["horizon"] != b["horizon"]:
                raise ValueError("Domain mismatch")
            grid = local_targets(read_bank(f, a), read_bank(f, b), float(a["km"]))
            arrays.append(grid)
            deltas.append(float(b["points"]) - float(a["points"]))
        total = np.sum(arrays, axis=0)
        count, old, new, gain, harm = total.sum(axis=0)
        if count != int(n) * len(seeds) or abs(mean(deltas) - (gain - harm) / count) > 1e-8:
            raise ValueError("Inconsistent aggregation")
        pid = digest(ids)
        pairs.append(
            dict(
                **info,
                pair=pid,
                parent=ids[0],
                child=ids[1],
                rule=rule,
                workload=workload,
                offered=int(n),
                banks=len(seeds),
                delta=mean(deltas),
                se=error(deltas),
                gain=gain / count,
                harm=harm / count,
                mixed=int(min(deltas) < 0 < max(deltas)) if len(seeds) > 1 else "",
                original_cases="|".join(x["key"] for x in rows[0]),
                edited_cases="|".join(x["key"] for x in rows[1]),
            )
        )
        for cell, (m, x, y, g, h) in enumerate(total):
            cells.append(
                dict(
                    pair=pid,
                    cell=cell,
                    count=int(m),
                    parent_sum=x,
                    child_sum=y,
                    gain_sum=g,
                    harm_sum=h,
                    delta=(g - h) / m if m else "",
                )
            )
    return inputs, labels, pairs, cells


def error(values):
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else ""


def weights(pairs):
    groups = defaultdict(set)
    freq = Counter()
    for p in pairs:
        groups[p["base"]].add(p["group"])
        freq[p["group"]] += 1
    for p in pairs:
        p["weight"] = 1 / (len(groups) * len(groups[p["base"]]) * freq[p["group"]])


def pack(tasks, outputs):
    seen = set()
    partial = BUNDLE.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for split in SPLITS:
            rows = [o for t, o in zip(tasks, outputs, strict=True) if t[1]["category"] == split]
            features, labels, pairs, local = [[x for o in rows for x in o[i]] for i in range(4)]
            weights(pairs)
            ids = {x["key"] for x in features}
            if (
                len(ids) != len(features)
                or ids & seen
                or len({x["pair"] for x in pairs}) != len(pairs)
                or len(local) != 16 * len(pairs)
            ):
                raise ValueError("Duplicate or missing records")
            seen.update(ids)
            for suffix, data in [
                ("inputs", features),
                ("labels", labels),
                ("pairs", pairs),
                ("local", local),
            ]:
                name = f"r4_3f_{split}_{suffix}.csv"
                path = REPORT / name
                temp = path.with_suffix(".partial")
                table(temp, data)
                temp.replace(path)
                z.write(path, split + "/" + suffix + ".csv")
            graphs = {x["graph"] for x in features}
            controls = {x["controls"] for x in features}
            for _, r, f, _ in tasks:
                if r["category"] != split:
                    continue
                for name, ids in [("graphs", graphs), ("controls", controls)]:
                    for k, v in json.loads((f / (name + ".json")).read_bytes()).items():
                        if k in ids:
                            if (v["digest"] if name == "graphs" else digest(v)) != k:
                                raise ValueError("Incorrect reference")
                            z.writestr(
                                split + "/" + name + "/" + k + ".json",
                                json.dumps(v, separators=(",", ":")),
                            )
                            ids.remove(k)
            if graphs or controls:
                raise ValueError("Missing drawing or controls")
        z.write(REPORT / "r4_3f_protocol.md", "protocol.md")
        z.write(revised.PROTOCOL, "radius_protocol.md")
        z.write(REPORT / "r4_3f_dataset.md", "README.md")
    with zipfile.ZipFile(partial) as z:
        if z.testzip():
            raise ValueError("Bundle CRC")
    partial.replace(BUNDLE)


def main():
    tasks = list(inputs())
    owners = {}
    inventory = []
    for phase, r, f, keys in tasks:
        meta = json.loads((f / "verified.json").read_bytes())
        owner = (phase, str(r.get("base", r["group"])), r["split"])
        signatures = meta.get("signatures") or [
            meta["row"][k] for k in ("parent_topology", "child_topology")
        ]
        for k in signatures:
            if owners.setdefault(k, owner) != owner:
                raise ValueError("Topology overlap")
        inventory.append(
            dict(
                phase=phase,
                group=r["group"],
                category=r["category"],
                cases=len(keys),
                folder=f.as_posix(),
                marker=sha(f / "verified.json"),
            )
        )
    with ProcessPoolExecutor(5) as pool:
        outputs = list(pool.map(process, tasks))
    pack(tasks, outputs)
    table(REPORT / "r4_3f_inventory.csv", inventory)
    files = {p.name: sha(p) for p in REPORT.glob("r4_3f_*.csv")}
    files["r4_3f_dataset.md"] = sha(REPORT / "r4_3f_dataset.md")
    dump(
        REPORT / "r4_3f_manifest.json",
        dict(
            version=version(),
            radius=revised.recipe(),
            release=sha(Path(__file__)),
            files=files,
            bundle=sha(BUNDLE),
            size=BUNDLE.stat().st_size,
        ),
    )
    print(Counter(x["category"] for x in inventory), BUNDLE.stat().st_size)


if __name__ == "__main__":
    main()
