"""Counterfactual geometry check. Never overwrite or admit the original warnings."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
from .r4_3e import (
    REPORT,
    ROOT,
    read,
    generate,
    smooth,
    compile_graph,
    table,
    skeleton,
    run_case,
    Domain,
    sample,
    scenarios,
    edit_scenario,
    registry,
    digest,
    recipe,
    sha,
)
from .r4_3d_design import draw
from .graph_v2 import Drawing, Link
from .net_v2 import convert
from .designs_v2 import validate_geometry


def redraw(g, d):
    original = generate(d)
    revised = smooth(d, original)
    key = lambda xy: tuple(round(z, 3) for z in xy)
    names = {key(l.points[0]): l.u for l in original.links}
    pts = {l.u: l.points[0] for l in revised.links}
    # Use both endpoints for nodes with only incoming streets.
    names.update({key(l.points[-1]): l.v for l in original.links})
    pts.update({l.v: l.points[-1] for l in revised.links})
    ids = [names[key(p)] for p in g.nodes]
    links = tuple(Link(ids[a.u], ids[a.v], (pts[ids[a.u]], pts[ids[a.v]])) for a in g.arcs)
    new = compile_graph(Drawing(links, protected=tuple(ids)), g.frame)
    validate_geometry([r.points for r in new.roads])
    if skeleton(new) != skeleton(g) or len(new.arcs) != len(g.arcs):
        raise ValueError("Topology drift")
    return new


def main():
    index = read(REPORT / "r4_3d_index.csv")
    rows = registry()
    out = []
    target = ROOT / "diagnostic" / digest([recipe(), sha(Path(__file__))])[:16]
    target.mkdir(parents=True, exist_ok=True)
    for x in read(REPORT / "r4_3d_coverage.csv"):
        if x["category"] != "review":
            continue
        i = int(x["group"])
        r = rows[i]
        old = Path(index[i]["folder"])
        a, b, _, d = draw(r, r["seed"])
        if (a.digest, b.digest) != (r["parent"], r["child"]):
            raise ValueError("Unmatched original")
        g, h = redraw(a, d), redraw(b, d)
        data = read(old / "cases.csv")
        for rule in sorted({v["rule"] for v in data}):
            p = next(s for s in scenarios(g) if s.rule == rule)
            for role, s in [("parent", p), ("child", edit_scenario(p, h))]:
                cases = [v for v in data if v["role"] == role and v["rule"] == rule]
                with TemporaryDirectory(dir=target) as tmp:
                    info, _ = convert(s.graph, s.policy, Path(tmp))
                result = dict(
                    group=i,
                    role=role,
                    rule=rule,
                    original=max(int(v["warnings"]) for v in cases),
                    revised=info["warnings"],
                    graph=s.graph.digest,
                    runtime_before="",
                    runtime_after="",
                    archive="",
                )
                if i == 71:
                    events = json.loads((old / "events.json").read_bytes())
                    for case in cases:
                        if case["key"] in events:
                            n, seed = int(case["offered"]), int(case["seed"])
                            offers = sample(Domain.square(r["km"]), case["workload"], seed, n)
                            if case["workload"] != "inbound":
                                raise ValueError("Unexpected workload")
                            replay = run_case(target, r, s, offers, n, seed)
                            result.update(
                                runtime_before=len(events[case["key"]]),
                                runtime_after=replay["runtime"],
                                archive=replay["archive"],
                            )
                out.append(result)
        print(i, flush=True)
    if len({x["group"] for x in out}) != 17 or sum(x["runtime_before"] or 0 for x in out) != 1:
        raise ValueError("Missing diagnostic")
    table(REPORT / "r4_3e_repair.csv", out)


if __name__ == "__main__":
    main()
