"""Final development inputs and reachability-preserving comparisons, separate from original panel."""

from dataclasses import asdict
from pathlib import Path
import json

from .r4_3c import REPORT, settings, read, table, sha, dump, digest
from .r4_3c_analysis import drivers, reroutes, paired, summarize, METRICS
from .r4_3c_audit import verify, verifier
from .r4_3c_corrected import corrected, guarded, version


def main():
    original = REPORT / "r4_3c_manifest.json"
    manifest = json.loads(original.read_bytes())
    if manifest["audit"] != verifier() or any(
        sha(REPORT / k) != h for k, h in manifest["files"].items()
    ):
        raise ValueError("Original audit mismatch")
    old = {r["key"]: r for r in read(REPORT / "r4_3c_labels.csv")}
    panel = list(corrected())
    if read(REPORT / "r4_3c_corrected_plan.csv") != [
        dict({k: str(v) for k, v in r.items()}, prior=a["key"]) for a, r in panel
    ]:
        raise ValueError("Correction design mismatch")
    index, labels, policies, drawings, same, adjustments = {}, {}, {}, {}, {}, []
    for prior, row in panel:
        name, rule, k = (row[j] for j in ("name", "rule", "key"))
        g, p, _ = guarded(name, rule)
        if row["graph"] != g.digest or digest(settings(p)) != row["controls"]:
            raise ValueError("Alias mismatch")
        if g.digest not in drawings:
            drawings[g.digest] = asdict(g)
        policies[row["controls"]] = settings(p)
        if k not in labels:
            if row["purpose"] == "guard":
                x = verify(row, {})
                y = old[prior["key"]]
                gained, changed = reroutes(drivers(prior), drivers(row))
                if (
                    gained
                    != int(y["no_path"]) - x["no_path"] + int(y["coincident"]) - x["coincident"]
                ):
                    raise ValueError("Unaccounted gain")
                adjustments.append(
                    dict(
                        key=k,
                        prior=prior["key"],
                        name=name,
                        rule=rule,
                        workload=row["workload"],
                        offered=row["offered"],
                        seed=row["seed"],
                        gained=gained,
                        changed=changed,
                        **{j: float(x[j]) - float(y[j]) for j in METRICS},
                    )
                )
                labels[k] = x
            else:
                labels[k] = old[k]
        # Original CSV fields and replayed numeric labels need identical comparison types.
        x = {j: str(v) for j, v in labels[k].items()}
        key = (row["graph"], row["seed"], row["offered"], row["workload"], x["mask"])
        if same.setdefault(key, x["drivers"]) != x["drivers"]:
            raise ValueError("Route drift")
        index[name, rule, row["workload"], row["seed"], row["offered"]] = {**row, **x}
    pairs, changes = paired(index)
    cells, banks, summary = summarize(pairs)
    products = dict(
        labels=list(labels.values()),
        adjustments=adjustments,
        pairs=pairs,
        reroutes=changes,
        cells=cells,
        banks=banks,
        summary=summary,
    )
    prefix = "r4_3c_corrected_"
    for name, rows in products.items():
        table(REPORT / (prefix + name + ".csv"), rows)
    dump(REPORT / (prefix + "settings.json"), policies)
    dump(REPORT / (prefix + "graphs.json"), drawings)
    files = [prefix + k + ".csv" for k in (*products, "plan")]
    files += [
        prefix + "settings.json",
        prefix + "graphs.json",
        "r4_3c_guard_protocol.md",
        "r4_3c_guard.csv",
        "r4_3c_scale.csv",
        original.name,
    ]
    dump(
        REPORT / (prefix + "manifest.json"),
        dict(
            scope="secondary_development",
            release_sha=sha(Path(__file__)),
            source=version(),
            verifier=verifier(),
            unique=len(labels),
            reruns=len(adjustments),
            rerun_offers=sum(x["offered"] for x in adjustments),
            totals={
                k: sum(int(r[k]) for r in labels.values())
                for k in (
                    "arrived",
                    "unfinished",
                    "not_inserted",
                    "coincident",
                    "no_path",
                    "unsnappable",
                    "conversion_warnings",
                )
            },
            files={k: sha(REPORT / k) for k in files},
        ),
    )


if __name__ == "__main__":
    main()
