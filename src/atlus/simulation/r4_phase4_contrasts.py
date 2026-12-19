"""Exploratory train-only matched panel after the registered static diagnostic."""

import csv
from collections import defaultdict
from statistics import mean
import io
import zipfile
import numpy as np
from .r4_phase4 import BUNDLE, LOCK, REPORT, PREFIX, sha, table


def summarize(rows, mode, n):
    v = np.asarray(rows)
    zero, static, absolute, cross = v.T
    diff = zero - static
    rng = np.random.default_rng(413)
    lo, hi = np.quantile(rng.choice(diff, (10000, len(diff))).mean(axis=1), [0.025, 0.975])
    return dict(
        cohort=mode,
        offered=n,
        bases=len(v),
        zero=zero.mean(),
        static=static.mean(),
        gain=diff.mean(),
        lower=lo,
        upper=hi,
        absolute=absolute.mean(),
        wins=int((diff > 1e-8).sum()),
        losses=int((diff < -1e-8).sum()),
        service_bias=cross.mean(),
    )


def main():
    if sha(BUNDLE) != LOCK:
        raise ValueError("Source changed")
    with zipfile.ZipFile(BUNDLE) as z:

        def read(name):
            return list(csv.DictReader(io.StringIO(z.read("train/" + name + ".csv").decode())))

        pairs = read("pairs")
        points = {x["key"]: float(x["points"]) for x in read("labels")}
    proxy = defaultdict(list)
    with (REPORT / (PREFIX + "probes.csv")).open() as f:
        for p in csv.DictReader(f):
            proxy[p["group"]].append(p)
    results = []
    for mode in ("common", "same27"):
        for n in [125, 2000] if mode == "common" else [125, 2000, 4000]:
            by_base = defaultdict(list)
            for x in pairs:
                if x["rule"] != "PFA" or x["workload"] != "inbound" or int(x["offered"]) != n:
                    continue
                if mode == "same27" and x["phase"] != "3f":
                    continue
                banks = proxy[x["group"]]
                if len(banks) != 2 or any(p["base"] != x["base"] for p in banks):
                    raise ValueError("Unmatched bank")
                e = [mean(float(p[k]) for p in banks) - points[x[k]] for k in ("parent", "child")]
                by_base[x["base"]].append(
                    [abs(float(x["delta"])), abs(e[1] - e[0]), mean(map(abs, e)), mean(e)]
                )
            if len(by_base) != (178 if mode == "common" else 27):
                raise ValueError("Missing bases")
            results.append(summarize([np.mean(v, axis=0) for v in by_base.values()], mode, n))
    table(REPORT / (PREFIX + "contrasts.csv"), results)


if __name__ == "__main__":
    main()
