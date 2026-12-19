"""After release, report same-seed differences with fixed historical cohorts."""

from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from .phase6_campaign import OUT, ROOT, read, sha, freeze


def contrast(matrix):
    matrix = np.asarray(matrix)
    rng = np.random.default_rng(61001)
    draws = rng.integers(len(matrix), size=(10000, len(matrix)))
    delta = matrix[:, 1] - matrix[:, 0]
    return dict(
        n=len(matrix),
        before=float(matrix[:, 0].mean()),
        after=float(matrix[:, 1].mean()),
        shift=float(delta.mean()),
        interval=np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
    )


def main():
    archive = read(OUT / "release.json")
    if (
        sha(OUT / "development.zip") != archive["archive"]
        or sha(OUT / "panel/index.json") != archive["signature"]
    ):
        raise ValueError("Changed release")
    panel = read(OUT / "panel/index.json")
    banks = read(OUT / "verified.json")
    if sha(OUT / "verified.json") != panel["verified"]:
        raise ValueError("Changed results")
    old = read(ROOT / "panel/index.json")
    new = {x["key"]: x for x in panel["rows"]}
    prior = read(ROOT / "mechanisms.json")
    out = {}
    for real in (False, True):
        for w in (2.5, 5.0):
            for j, load in enumerate((125, 2000)):
                groups = defaultdict(list)
                for k, items in prior.items():
                    row = old["rows"][int(k)]
                    if row["real"] != real or row["width"] != w:
                        continue
                    if row["group"] in panel["excluded"]:
                        continue
                    current = new[row["key"]]
                    scores = [banks[h] for h in current["bank_ids"][j]]
                    a, b = items[j], scores
                    if sorted(v["seed"] for v in a) != sorted(v["seed"] for v in b):
                        raise ValueError("Population drift")

                    def metrics(reps, original):
                        dist = None
                        if load == 125:
                            if original:
                                # Recover the true traveled length and graph total from the exact input ledger.
                                import zipfile, io, csv, xml.etree.ElementTree as ET

                                ratios = []
                                for r in reps:
                                    with zipfile.ZipFile(r["archive"]) as z:
                                        t = ET.fromstring(z.read("trips.xml"))
                                        ledger = csv.DictReader(
                                            io.StringIO(z.read("ledger.csv").decode())
                                        )
                                        actual = sum(
                                            float(v.get("routeLength"))
                                            for v in t
                                            if float(v.get("arrival")) >= 0
                                        )
                                        expected = sum(
                                            float(x["route_m"])
                                            for x in ledger
                                            if x["status"] == "arrived"
                                        )
                                        ratios.append(actual / expected - 1)
                            else:
                                ratios = [r["measured"] / r["graph_m"] - 1 for r in reps]
                            dist = 100 * np.mean(ratios)
                        return [
                            np.mean([v[m] for v in reps])
                            for m in (("service" if original else "points"), "completion")
                        ] + ([dist] if dist is not None else [])

                    groups[row["group"]].append([metrics(a, True), metrics(b, False)])
                X = np.array([np.mean(v, 0) for _, v in sorted(groups.items())])
                name = ("real" if real else "synthetic") + f"/{w}/{load}"
                out[name] = {
                    key: contrast(X[:, :, i])
                    for i, key in enumerate(
                        ["service", "completion"] + (["extra_distance_pct"] if load == 125 else [])
                    )
                }
    freeze(OUT / "paired.json", out)
    for name, x in out.items():
        print(name, x, flush=True)


if __name__ == "__main__":
    main()
