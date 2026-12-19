"""Fresh bank diagnostics and isolated evaluation archives. Never replace R4D labels."""

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import r4d_transfer as d

ROOT = Path("dataset/outputs/r4p5")
ROSTER = d.REPORT / "r4_phase5_cities.csv"


def inventory():
    manifest = d.ROOT / "sources.json"
    if d.sha(manifest) != "ec0c54df80db58e381ee31bf37536b7876e3e4d266a0d02e899e104adc50ccc9":
        raise ValueError("Source drift")
    meta = {r["city"]: r for r in json.loads(manifest.read_bytes())}
    rows = list(csv.DictReader(ROSTER.read_text().splitlines()))
    if len(rows) != 79 or set(meta) != {r["city"] for r in rows}:
        raise ValueError("City ledger")
    for r in rows:
        src = meta[r["city"]]
        if src["group"] != r["group"] or (not src["exclude"]) != (r["role"] == "development"):
            raise ValueError("City role")
        yield {**src, **r}


def diagnostics():
    extra, controls = [], []
    for row in inventory():
        if row["role"] != "development":
            continue
        for km in d.WIDTHS:
            file = d.ROOT / row["city"] / str(km) / "record.json"
            if not file.exists():
                continue
            cases = json.loads(file.read_bytes())["cases"]
            values = np.array(
                [
                    [[x[k] for k in ("points", "completion")] for x in cases if x["load"] == n]
                    for n in d.LOADS
                ]
            )
            if (
                abs(values[:, 0] - values[:, 1]).max() >= 10
                or values[0, :, 1].mean() - values[1, :, 1].mean() >= 10
            ):
                extra.append((row, km))
            elif km == 2.5:
                controls.append((row, km))
    controls.sort(key=lambda x: hashlib.sha256(("atlus5/outer/" + x[0]["group"]).encode()).digest())
    if len(extra) != 6:
        raise ValueError("Changed diagnostic population")
    return [(r, k, 5200101, 6, "diagnostics") for r, k in extra + controls[:3]]


def worker(job):
    row, km, seed, count, role = job
    folder = ROOT / role / row["city"] / str(km)
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "record.json"
    if final.exists():
        info = json.loads(final.read_bytes())
        if len(info["cases"]) != count * 2 or any(
            d.sha(folder / x["file"]) != x["sha"] for x in info["cases"]
        ):
            raise ValueError("Saved banks changed")
        return
    try:
        g, details = d.connected(list(d.roads(row)), km)
        scale = np.array([111320 * np.cos(np.deg2rad(row["center"][1])), 111320])
        if (
            len(g.arcs) > 7592
            or np.min(abs((np.array(row["bounds"]).reshape(2, 2) - row["center"]) * scale))
            < km * 500
        ):
            raise ValueError("Outside support")
        s = next(d.scenarios(g))
        if s.rule != "PFA":
            raise ValueError("Policy")
        if role == "diagnostics":
            old = json.loads((d.ROOT / row["city"] / str(km) / "record.json").read_bytes())
            if old["graph"] != g.digest:
                raise ValueError("Changed network")
        cases = []
        for i in range(seed, seed + count):
            for n in d.LOADS:
                spec = d.specification(dict(km=km), s, "inbound", n, i)
                offers = d.sample(d.Domain.square(km), "inbound", i, n)
                path = folder / (spec["key"] + ".zip")
                with TemporaryDirectory(dir=folder) as tmp:
                    work = Path(tmp)
                    if not path.exists():
                        d.simulate(spec, s, offers, work).replace(path)
                    d.audit(path, spec, s, offers, work)
                    res = d.load(path, spec)
                cases.append(
                    dict(
                        seed=i,
                        load=n,
                        file=path.name,
                        sha=d.sha(path),
                        runtime=res["warnings"],
                        points=res["points"],
                        completion=100 * res["counts"].get("arrived", 0) / n,
                    )
                )
        d.freeze(final, dict(**details, km=km, city=row["city"], cases=cases))
        print(role, row["city"], km, len(cases), flush=True)
    except Exception as e:
        (folder / "error.json").write_text(json.dumps(dict(reason=str(e))))
        print(role, row["city"], km, "quarantine", str(e)[:160], flush=True)


def main(role):
    if role == "diagnostics":
        jobs = diagnostics()
    else:
        if role not in ("calibration", "confirmation"):
            raise ValueError(role)
        rows = sorted((r for r in inventory() if r["role"] == role), key=lambda r: r["city"])
        start = 5300101 if role == "calibration" else 5400101
        jobs = [
            (r, k, start + 10 * i, 4, "sealed/" + role)
            for i, r in enumerate(rows)
            for k in d.WIDTHS
        ]
    (ROOT / role).mkdir(parents=True, exist_ok=True)
    d.freeze(ROOT / role / "jobs.json", [list((r["city"], k, i, n)) for r, k, i, n, _ in jobs])
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(worker, jobs))


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
