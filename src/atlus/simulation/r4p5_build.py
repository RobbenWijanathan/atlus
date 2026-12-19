"""Build an immutable development panel. Read only the train namespace of the release."""

import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from . import r4b_features as f
from .r4b_data import Panel as Original, ROOT as OLD, digest
from .r4p5_features import features, verify
from .r4p5_banks import inventory, ROOT, d


def read_graph(z, x):
    raw = json.loads(z.read("train/graphs/" + x["graph"] + ".json"))
    c = json.loads(z.read("train/controls/" + x["controls"] + ".json"))
    raw.update(
        frame=f.Frame(**raw["frame"]),
        roads=tuple(f.Road(**r) for r in raw["roads"]),
        arcs=tuple(f.Arc(**a) for a in raw["arcs"]),
    )
    return f.Graph(**raw), c


def save(key, g, c, x, file):
    a = features(g, c, float(x["km"]), x["workload"], int(x["radius"]), int(x["offered"]))
    with np.load(file) as b:
        verify(a, b)
        a["common"] = b["common"]
    path = ROOT / "panel" / "maps" / (key + ".npz")
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        **{
            k: np.asarray(v, dtype=np.float32 if v.dtype.kind == "f" else np.int32)
            for k, v in a.items()
        },
    )
    tmp.replace(path)


def chunk(xs):
    with zipfile.ZipFile(f.BUNDLE) as z:
        for x in xs:
            k = x["key"]
            if not (ROOT / "panel" / "maps" / (k + ".npz")).exists():
                g, c = read_graph(z, x)
                save(k, g, c, x, OLD / "features" / (k + ".npz"))
    print("batch", len(xs), flush=True)


def synthetic(p, meta):
    def match(i):
        return tuple(
            tuple(
                meta[p.pairs[i][side]][k] for k in ("graph", "controls", "km", "workload", "radius")
            )
            for side in ("parent", "child")
        )

    lows = {match(i): i for i, x in enumerate(p.pairs) if p.primary[i] and x["offered"] == "125"}
    if len(lows) != 232:
        raise ValueError("Primary profiles")
    groups = {}
    rows = []
    for i, x in enumerate(p.pairs):
        profile = bool(p.primary[i])
        if profile and x["offered"] == "125":
            continue
        j = lows.pop(match(i)) if profile else i
        if p.base[j] != p.base[i] or not np.array_equal(p.common[i, :, :3], p.common[j, :, :3]):
            raise ValueError("Load join")
        for side, name in enumerate(("parent", "child")):
            k = x[name]
            if groups.setdefault(meta[k]["graph"], x["base"]) != x["base"]:
                raise ValueError("Geometry leak")
            rows.append(
                dict(
                    key=k,
                    group=x["base"],
                    roles=x["roles"],
                    real=False,
                    profile=profile,
                    pair=x["pair"],
                    side=side,
                    width=float(x["km"]),
                    work=x["workload"],
                    rule=x["rule"],
                    rate=int(x["offered"]),
                    family=x["family"],
                    edit=x["edit"],
                    banks=int(x["banks"]),
                    weight=float(x["weight"]) * (2 if profile else 1) / 2,
                    y=p.y[[j, i], side][:, [0, 2]].tolist(),
                )
            )
    if lows or len(rows) != 1050 or len(groups) == 0 or sum(r["profile"] for r in rows) != 464:
        raise ValueError("Wrong training panel")
    return rows


def real(admission):
    meta = {x["city"]: x for x in inventory() if x["role"] == "development"}
    groups = {}
    for review in admission["windows"]:
        if review["accepted"]:
            groups.setdefault(review["city"], []).append(review)
    for city, items in groups.items():
        links = list(d.roads(meta[city]))
        for w in items:
            km = w["km"]
            src = d.ROOT / city / str(km)
            if digest(src / "record.json") != w["record"]:
                raise ValueError("Archive changed")
            record = json.loads((src / "record.json").read_bytes())
            g, _ = d.connected(links, km)
            cfg = d.settings(next(d.scenarios(g)).policy)
            for n in d.LOADS:
                if digest(src / f"{n}.npz") != record["features"][str(n)]:
                    raise ValueError("Feature digest")
            with np.load(src / "125.npz") as a, np.load(src / "2000.npz") as b:
                np.testing.assert_allclose(a["common"][:3], b["common"][:3])
            save(
                w["record"],
                g,
                cfg,
                dict(km=km, workload="inbound", radius=500, offered=2000),
                src / "2000.npz",
            )
            y = [
                np.mean(
                    [[v["points"], v["completion"]] for v in record["cases"] if v["load"] == n], 0
                )
                / 100
                for n in d.LOADS
            ]
            yield dict(
                key=w["record"],
                group=city,
                roles=w["roles"],
                real=True,
                profile=True,
                pair=None,
                side=None,
                width=km,
                work="inbound",
                rule="PFA",
                rate=2000,
                family="street",
                edit=None,
                banks=2,
                weight=1 / len(items),
                y=np.array(y).tolist(),
                flags=w["flags"],
            )


def build():
    f.verify()
    p = Original()
    with zipfile.ZipFile(f.BUNDLE) as z:
        meta = {x["key"]: x for x in f.rows(z, "inputs")}
    rows = synthetic(p, meta)
    folder = ROOT / "panel"
    (folder / "maps").mkdir(exist_ok=True, parents=True)
    d.freeze(
        folder / "compiler.json",
        dict(code=digest(Path(__file__).with_name("r4p5_features.py")), bundle=f.LOCK),
    )
    xs = [meta[k] for k in sorted({r["key"] for r in rows})]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(chunk, [xs[i : i + 25] for i in range(0, len(xs), 25)]))
    if not (ROOT / "admission.json").exists() or not (ROOT / "overlap.json").exists():
        print("Synthetic maps ready. Waiting for real review.")
        return
    if json.loads((ROOT / "overlap.json").read_bytes())["clashes"]:
        raise ValueError("Source collision")
    admission = json.loads((ROOT / "admission.json").read_bytes())
    rows.extend(real(admission))
    files = {}
    for r in rows:
        path = folder / "maps" / (r["key"] + ".npz")
        files[r["key"]] = digest(path)
    d.freeze(
        folder / "index.json",
        dict(
            rows=rows,
            mixed=admission["mixed"],
            files=files,
            quality=digest(ROOT / "admission.json"),
            overlap=digest(ROOT / "overlap.json"),
        ),
    )
    print("Panel", len(rows), admission["mixed"])


if __name__ == "__main__":
    build()
