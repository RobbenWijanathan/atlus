"""Check all v2 network builds without running traffic or fitting a model."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .geometry import table
from .graph_v2 import from_catalog
from .net_v2 import convert
from .plan_inbound_v2 import REPORT, POLICIES
from .policy_v2 import realize
from .preflight_v2 import jobs


def check(job):
    row, codes = job
    graph = from_catalog(row)
    rows = []
    reference = None
    with TemporaryDirectory() as tmp:
        for code in codes:
            result = dict(
                city_id=row["city_id"],
                graph=graph.digest,
                policy=code,
                warnings=0,
                warning_types="",
                error="",
            )
            folder = Path(tmp) / code
            try:
                stats, phases = convert(graph, realize(graph, code), folder)
                result["warnings"] = stats["warnings"]
                if code == "SFA":
                    reference = phases
                elif code.startswith("S"):
                    if reference is None or any(reference.get(k) != v for k, v in phases.items()):
                        raise ValueError("Policy-dependent timing")
            except Exception as exc:
                result["error"] = repr(exc)
            log = folder / "netconvert.log"
            if log.exists():
                kinds = Counter(
                    " ".join(line.split()[1:3])
                    for line in log.read_text(encoding="utf8").splitlines()
                    if line.startswith("Warning:")
                )
                result["warning_types"] = "|".join(f"{k}={n}" for k, n in sorted(kinds.items()))
            rows.append(result)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--signals-only", action="store_true")
    args = parser.parse_args()
    codes = (
        tuple(p for p in POLICIES if p.startswith("S")) if args.signals_only else (*POLICIES, "LFA")
    )
    output = "ann_v2_signals.csv" if args.signals_only else "ann_v2_conversion.csv"
    with ProcessPoolExecutor(args.workers) as pool:
        records = []
        for batch in pool.map(check, [(r, codes) for r, _ in jobs()]):
            records.extend(batch)
            if len(records) % (10 * len(codes)) == 0:
                print(len(records), Counter(r["error"] for r in records).most_common(3), flush=True)
    table(REPORT / output, records)
    print("Verified", sum(not r["error"] for r in records), "of", len(records))
    if any(r["error"] for r in records):
        raise SystemExit(1)
