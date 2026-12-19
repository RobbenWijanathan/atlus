"""Geometry sensitivity in the previously verified 6D intervention."""

import json
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from .p7_evaluate import ROOT, read, sha
from .phase6d_stats import Cities

D = ROOT.parent / "r4p6d"


def relation(x, y, city):
    w = np.vstack([city.w, city.boot])
    x = x - w @ x[:, None]
    y = y - w @ y[:, None]
    den = np.sqrt((w * x * x).sum(1) * (w * y * y).sum(1))
    good = den > 1e-14
    corr = (w * x * y).sum(1)[good] / den[good]
    if not good[0]:
        raise ValueError("Unidentified")
    return dict(
        r=float(corr[0]),
        ci=np.percentile(corr[1:], [2.5, 97.5]).tolist(),
        missing=int((~good).sum()),
    )


def run():
    baseline = {r["key"]: r for r in read(ROOT / "storage.json")["data"]}
    good = read(D / "verified.json")["good"]
    meta = {r["key"]: r for r in read(D / "manifest.json")}
    rows = []
    for row in read(D / "profiles.json"):
        if "freshradius6" not in row or "freshbaseline" not in row:
            continue
        key = row["key"]
        if row["city"] != baseline[key]["group"]:
            raise ValueError("City join")
        sets = {}
        for arm in ("radius6", "baseline"):
            jobs = sorted(
                (
                    j
                    for j in meta[key]["jobs"]
                    if j["arm"] == arm and j["cohort"] == "fresh" and j["load"] == 2000
                ),
                key=lambda j: j["seed"],
            )
            np.testing.assert_array_equal([j["seed"] for j in jobs], row["seeds"])
            values = []
            for j in jobs:
                result = good[j["digest"]]
                values.append([result["points"], int(result["state"] == "standstill")])
            sets[arm] = np.array(values)
            np.testing.assert_allclose(sets[arm], np.array(row["fresh" + arm])[:, [1, 5]])
            if arm == "radius6":
                h = jobs[0]["digest"]
        file = D / "banks" / (h + ".zip")
        if sha(file) != good[h]["sha"]:
            raise ValueError("Altered run drift")
        with np.load(ROOT / "panel/maps" / (key + ".npz")) as z:
            w = z["arc"][:, 22].astype("d")
        with zipfile.ZipFile(file) as z:
            ext = np.full(len(w), np.nan)
            for e in ET.fromstring(z.read("base.net.xml")).findall("edge"):
                if e.get("id").startswith("e"):
                    ext[int(e.get("id")[1:])] = float(e.find("lane").get("length"))
        if not np.isfinite(ext).all() or (ext <= 0).any():
            raise ValueError("External coverage")
        change = sets["radius6"] - sets["baseline"]
        rows.append(
            dict(
                key=key,
                group=row["city"],
                short=100 * ((w @ (ext < 7.5)) / w.sum() - baseline[key]["external_short"]),
                tiny=100 * ((w @ (ext < 0.21)) / w.sum() - baseline[key]["external_tiny"]),
                harm=-change[:, 0].mean(),
                H=100 * change[:, 1].mean(),
                introduced=int(sum(change[:, 1] > 0)),
                removed=int(sum(change[:, 1] < 0)),
            )
        )
    city = Cities([r["group"] for r in rows])
    assert (
        len(rows) == 55 and city.n == 31 and sum(x["introduced"] + x["removed"] for x in rows) == 29
    )
    x = {
        k: np.array([r[k] for r in rows])
        for k in ("H", "harm", "short", "tiny", "introduced", "removed")
    }
    report = {}
    for key in x:
        if key in ("introduced", "removed"):
            continue
        a = x[key]
        s = report[key] = dict(
            mean=float(city.w @ a), ci=np.percentile(city.boot @ a, [2.5, 97.5]).tolist()
        )
        if key in ("short", "tiny"):
            s.update(H=relation(a, x["H"], city), harm=relation(a, x["harm"], city))
            for label, mask in [
                ("increase", a > 1e-8),
                ("decrease", a < -1e-8),
                ("unchanged", abs(a) <= 1e-8),
            ]:
                s[label] = [
                    int(mask.sum()),
                    int(x["introduced"][mask].sum()),
                    int(x["removed"][mask].sum()),
                ]
    (ROOT / "paired.json").write_text(
        json.dumps(dict(summary=report, rows=rows), allow_nan=False, indent=2)
    )
    print(report)


if __name__ == "__main__":
    run()
