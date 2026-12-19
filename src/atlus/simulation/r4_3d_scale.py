"""Independent high-order probes. Never included in the development fit."""

from dataclasses import asdict
from itertools import product
from tempfile import TemporaryDirectory
from pathlib import Path
import csv
import zipfile
import io
from statistics import mean, median

from .r4_3d_design import FAMILIES, build, Design, skeleton, registry
from .r4_3d_run import (
    ROOT,
    REPORT,
    source,
    table,
    dump,
    digest,
    settings,
    specification,
    sha,
    simulate,
    audit,
    sample,
    Domain,
)
from .r4_infrastructure import scenarios
from .plan_inbound_v2 import read


def main():
    protocol = REPORT / "r4_3d_scale_protocol.md"
    recipe = dict(source=source(), probe=sha(Path(__file__)), protocol=sha(protocol))
    target = ROOT / "scale" / digest(recipe)
    target.mkdir(exist_ok=True, parents=True)
    known = {r[k] for r in registry() for k in ("parent_topology", "child_topology")}
    limits = {
        r["feature"]: (float(r["real_p05"]), float(r["real_p95"]))
        for r in read(REPORT / "r4_structure.csv")
    }
    results = []
    for i, (family, (side, km), rep) in enumerate(
        product(FAMILIES, ((32, 10.0), (54, 20.0)), range(2))
    ):
        design = Design(family, side, km, seed=870000 + i, redundancy=0.54, one_way=0.85)
        g = build(design)
        key = skeleton(g)
        if key in known:
            raise ValueError("Topology overlap")
        known.add(key)
        s = next(scenarios(g))
        assert s.rule == "PFA"
        features = dict(
            nodes=len(g.nodes),
            mean_degree=2 * len(g.roads) / len(g.nodes),
            one_way_share=2 - len(g.arcs) / len(g.roads),
            mean_length_m=mean(x.length for x in g.roads),
        )
        inside = sum(lo <= features[k] <= hi for k, (lo, hi) in limits.items())
        dump(
            target / (g.digest + ".json"),
            dict(
                graph=asdict(g), controls=settings(s.policy), design=asdict(design), recipe=recipe
            ),
        )
        for n, seed in product((125, 2000), (880000 + i * 2, 880001 + i * 2)):
            spec = specification(dict(km=km), s, "inbound", n, seed)
            path = target / (spec["key"] + ".zip")
            offers = sample(Domain.square(km), "inbound", seed, n)
            with TemporaryDirectory(dir=target) as tmp:
                folder = Path(tmp)
                new = path if path.exists() else simulate(spec, s, offers, folder)
                row, _ = audit(new, spec, s, offers, folder)
                if new != path:
                    new.replace(path)
            with zipfile.ZipFile(path) as z:
                records = csv.DictReader(io.StringIO(z.read("ledger.csv").decode()))
                ratios = [
                    float(r["route_m"]) / float(r["distance"]) for r in records if r["route_m"]
                ]
            results.append(
                dict(
                    probe=i,
                    split="scale_only",
                    family=family,
                    topology=key,
                    **features,
                    inside=inside,
                    median_route_ratio=median(ratios),
                    **row,
                )
            )
            dump(target / "progress.json", dict(completed=len(results), total=48))
        print(i, len(results), flush=True)
    table(REPORT / "r4_3d_scale.csv", results)
    dump(
        REPORT / "r4_3d_scale.json",
        dict(recipe=recipe, folder=target.as_posix(), data=sha(REPORT / "r4_3d_scale.csv")),
    )


if __name__ == "__main__":
    main()
