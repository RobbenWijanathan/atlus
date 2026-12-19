"""Complete the three missing low-load replicates per Phase 3E drawing."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import time
from xml.etree import ElementTree as ET
import zipfile
import numpy as np

from .phase6_campaign import OUT, ROOT, REPORT, read, freeze, sha, worker, records
from .r4_demand import sample, Domain
from .r4_score import horizon


def inputs(manifest):
    info = records(REPORT, "r4_3f_train_inputs.csv")

    def key(x):
        return tuple(x[k] for k in ("graph", "controls", "km", "workload", "radius"))

    low = {key(x): x["key"] for x in info if x["offered"] == "125"}
    high = {x["key"]: low[key(x)] for x in info if x["offered"] == "2000" and key(x) in low}
    primary = {
        r["key"] for r in read(ROOT / "panel/index.json")["rows"] if r["profile"] and not r["real"]
    }
    if set(high) != primary or len(low) != 464:
        raise ValueError("Unmatched profiles")
    jobs = {x["digest"]: x for x in manifest["jobs"]}

    def keyed(k):
        seq = manifest["index"][k]
        by = {jobs[d]["seed"]: jobs[d] for d in seq}
        if len(by) != len(seq):
            raise ValueError("Duplicate seed")
        return by

    extra = []
    for a, b in sorted(high.items()):
        lo, hi = keyed(b), keyed(a)
        if lo.keys() == hi.keys():
            continue
        if len(lo) != 1 or len(hi) != 4 or not lo.keys() < hi.keys():
            raise ValueError("Unexpected imbalance")
        for seed in sorted(hi.keys() - lo.keys()):
            extra.append((b, hi[seed]))
    if len(extra) != 432:
        raise ValueError("Wrong extension size")
    return high, extra


def prefix(job):
    key, j = job
    source = Path(j["path"])
    if sha(source) != j["digest"] or j["load"] != 2000 or j["real"]:
        raise ValueError("Source mismatch")
    with zipfile.ZipFile(source) as z:
        spec = json.loads(z.read("result.json"))
        net = z.read("base.net.xml")
        drivers = ET.fromstring(z.read("drivers.xml"))
        rows = list(csv.DictReader(io.StringIO(z.read("ledger.csv").decode())))[:125]
    offers = sample(Domain.square(j["width"]), "inbound", j["seed"], 125)
    if spec["workload"] != "inbound" or offers.driver != spec["driver"]:
        raise ValueError("Wrong demand")
    coords = np.array(
        [
            [float(r[k]) for k in ("x0", "y0", "x1", "y1", "scheduled", "speed_factor", "stratum")]
            for r in rows
        ]
    )
    np.testing.assert_allclose(
        coords,
        np.column_stack(
            (offers.xy.reshape(125, 4), offers.scheduled, offers.speeds, offers.strata)
        ),
        atol=1e-8,
        rtol=0,
    )
    for v in list(drivers):
        if int(v.get("id")) >= 125:
            drivers.remove(v)
    for r in rows:
        if r["status"] in ("arrived", "unfinished", "not_inserted"):
            r["status"] = "unfinished"
        for k in ("seconds", "u3", "u4", "u5", "arrival", "depart"):
            r.pop(k, None)
    ledger = io.StringIO()
    writer = csv.DictWriter(ledger, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data = {
        k: spec[k] for k in ("graph", "seed", "driver", "arguments", "km", "workload", "controls")
    }
    data.update(offered=125, horizon=horizon(offers), source=j["digest"])
    args = data["arguments"]
    args[args.index("--end") + 1] = str(data["horizon"])
    path = OUT / "prefix" / (j["digest"] + ".zip")
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        for name, val in [
            ("base.net.xml", net),
            ("drivers.xml", ET.tostring(drivers)),
            ("ledger.csv", ledger.getvalue()),
            ("result.json", json.dumps(data)),
        ]:
            z.writestr(zipfile.ZipInfo(name), val)
    tmp.replace(path)
    return dict(j, load=125, path=str(path), digest=sha(path), parent_source=j["digest"], input=key)


def main():
    (OUT / "prefix").mkdir(exist_ok=True)
    high, extra = inputs(read(OUT / "manifest.json"))
    freeze(
        OUT / "extension_lock.json",
        {
            str(p): sha(p)
            for p in (
                Path(__file__),
                OUT / "lock.json",
                REPORT / "r4_phase6a_extension.md",
                Path(__file__).with_name("r4_demand.py"),
            )
        },
    )
    with ProcessPoolExecutor(2) as pool:
        jobs = list(pool.map(prefix, extra))
        freeze(OUT / "supplement.json", dict(jobs=jobs, high=high))
        print(len(jobs), "matched low loads", flush=True)
        futures = {pool.submit(worker, j): j for j in jobs}
        with (OUT / "extra.jsonl").open("a") as log:
            for n, future in enumerate(as_completed(futures), 1):
                k, h, r = future.result()
                print(
                    json.dumps(dict(key=k, sha=h, seconds=r["seconds"], t=time.time())),
                    file=log,
                    flush=True,
                )
                if n % 25 == 0 or n == len(jobs):
                    print(n, flush=True)


if __name__ == "__main__":
    main()
