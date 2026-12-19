"""Locked C1 validation interventions. Never change the production label directory."""

from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from types import FunctionType
import json
import time
import numpy as np
import shapely as sh
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from . import c1_simulate as sim
from .c1_graphs import ROOT, paths, read_graph, save, d
from .c1_plan import seed
from .c1_queue import lock_id, free_gb, FREEZE, verify_v1, V1
from .c1_checkpoint import verify_record
from .graph_v2 import Link, Drawing, compile_graph
from .r4_demand import sample, snap
from .routing_v2 import assign, Position, Bank, Trip

OUT = ROOT / "interventions"
PROBE = 4101009


def read(file):
    return json.loads(file.read_bytes())


def panel():
    task = read(ROOT / "ann/restored/fit-200/study/group/mixed/N-71/task.json")
    file = Path(task["evaluation"]) / "panel.json"
    if d.sha(file) != task["evaluation_sha"]:
        raise ValueError("Reference changed")
    return read(file)["records"]


def selection():
    eligible = {r["id"]: r for r in read(ROOT / "plan.json") if r["split"] == "validation"}
    groups = defaultdict(list)
    for r in panel():
        if r["kind"] == "crop" and r["split"] == "validation":
            groups[r["group"]].append(eligible[r["id"]])
    # Stratify by preassigned width, with one vote per validation city.
    chosen = []
    for j, g in enumerate(sorted(groups, key=lambda x: seed(x + "/intervention"))):
        width = (1.0, 2.5, 5.0)[j % 3]
        chosen.append(min(groups[g], key=lambda r: (abs(r["km"] - width), r["id"])))
    # Additional whole footprints are separately tagged in analysis.
    return chosen + [
        r
        for r in eligible.values()
        if r["kind"] == "full"
        and all((sim.RUNS / r["id"] / f"{i}.json").exists() for i in range(4))
    ]


def flow(g, domain, pattern):
    offers = sample(domain, pattern, PROBE, 512)
    ids, pos, _ = snap(g, offers.xy, 500)
    trips = tuple(
        Trip(
            Position(int(ids[i, 0]), pos[i, 0]),
            Position(int(ids[i, 1]), pos[i, 1]),
            float(offers.metres[i]),
            int(offers.scheduled[i]),
        )
        for i in np.flatnonzero(ids.min(axis=1) >= 0)
    )
    routes = assign(g, [True] * len(g.movements), Bank(g.digest, trips)).routes
    return Counter(
        idx for r in routes if r and r.metres > 1e-5 for idx in {g.arcs[a].road for a in r.arcs}
    )


def connector(g, domain, usage):
    # Short, non-crossing links with a large existing two-way detour.
    points = np.asarray(g.nodes)
    tree = cKDTree(points)
    lines = [sh.LineString(r.points) for r in g.roads]
    idx = sh.STRtree(lines)
    hot = Counter()
    for i, v in sorted(usage.items()):
        for node in (g.roads[i].u, g.roads[i].v):
            hot[node] += v
    nodes = sorted(hot, key=lambda n: (-hot[n], n))[:48]
    edge = {}
    for a in g.arcs:
        edge[a.u, a.v] = min(a.length, edge.get((a.u, a.v), np.inf))
    if not nodes:
        raise ValueError("No visited roads")
    A = csr_matrix((list(edge.values()), tuple(zip(*edge))), shape=(len(points),) * 2)
    best = None
    for j, u in enumerate(nodes):
        ds = dijkstra(A, indices=u)
        rev = dijkstra(A.T, indices=u)
        for v in sorted(tree.query_ball_point(points[u], 350.0)):
            if u == v or (u, v) in edge or (v, u) in edge:
                continue
            dist = np.linalg.norm(points[v] - points[u])
            if dist < 35:
                continue
            detour = min(2000.0, ds[v], rev[v]) - dist
            rank = (float(detour), -u, -v)
            if detour < 50 or (best and rank <= best):
                continue
            path = sh.LineString([points[u], points[v]])
            if not domain.polygon.covers(path):
                continue
            for i in idx.query(path, predicate="intersects"):
                road = g.roads[i]
                if not {u, v}.intersection([road.u, road.v]) or not path.intersection(
                    lines[i]
                ).equals(sh.Point(points[u if u in (road.u, road.v) else v])):
                    break
            else:
                best = rank
    if not best:
        raise ValueError("No admissible connector")
    return -best[1], -best[2]


def rebuild(g, closed=None, extra=None):
    if (
        g.frame.center != (0.0, 0.0)
        or g.frame.angle_deg
        or len(g.movements) != sum(len(a) * len(b) for a, b in zip(g.incoming, g.outgoing))
    ):
        raise ValueError("Unsupported graph")
    links = []
    for a in g.arcs:
        if a.road == closed:
            continue
        r = g.roads[a.road]
        links.append(
            Link(str(a.u), str(a.v), r.points[::-1] if a.reverse else r.points, r.access, r.level)
        )
    if extra is not None:
        for u, v in (extra, extra[::-1]):
            links.append(Link(str(u), str(v), (g.nodes[u], g.nodes[v])))
    # Preserve existing intersections. A closure must not silently merge adjacent links.
    graph = compile_graph(
        Drawing(tuple(links), protected=tuple(sorted({l.u for l in links} | {l.v for l in links}))),
        g.frame,
    )
    if len(graph.arcs) != len(links) or len(graph.roads) != len(g.roads) - (closed is not None) + (
        extra is not None
    ):
        raise ValueError("Additional changes")
    return graph


def setup(r):
    if r["split"] != "validation" or r["policy"] != "PFA" or PROBE in r["seeds"]:
        raise ValueError("Invalid case")
    k = r["id"]
    folder = OUT / k
    folder.mkdir(exist_ok=True, parents=True)
    meta = read(paths(r)[0])
    g, domain = read_graph(r, meta)
    if rebuild(g).digest != g.digest:
        raise ValueError("Graph round trip changed")
    usage = flow(g, domain, r["pattern"])
    if not usage:
        raise ValueError("No routed probe")
    close = min(usage, key=lambda i: (-usage[i], i))
    plan = dict(parent=g.digest, close=close, probe_trips=usage[close])
    try:
        plan["add"] = list(connector(g, domain, usage))
    except ValueError as exc:
        if str(exc) != "No admissible connector":
            raise
        plan["excluded"] = str(exc)
    save(folder / "plan.json", plan)
    return plan


def child(g, plan, op):
    if plan["parent"] != g.digest or op not in ("close", "add"):
        raise ValueError("Graph identity")
    return rebuild(g, closed=plan[op]) if op == "close" else rebuild(g, extra=plan[op])


def run_edit(r, op, lock):
    folder = OUT / r["id"]
    plan = read(folder / "plan.json") if (folder / "plan.json").exists() else setup(r)
    if op not in plan:
        return "infeasible"
    meta = read(paths(r)[0])
    graph, domain = read_graph(r, meta)
    edited = child(graph, plan, op)
    ident = r["id"] + "-" + op
    job = dict(r, id=ident)
    record = folder / (op + ".json")
    save(record, dict(graph=edited.digest, arcs=len(edited.arcs), row=job))
    # Run exactly the immutable C1 simulator with isolated output and graph bindings.
    f = sim.simulate
    evaluate = FunctionType(
        f.__code__,
        dict(
            f.__globals__,
            RUNS=OUT / "labels",
            paths=lambda row: (record, None),
            read_graph=lambda row, m: (edited, domain),
        ),
    )
    for i in range(4):
        if time.time() >= FREEZE or (OUT / "PAUSE").exists():
            return "pending"
        a = verify_record(r, meta, i, lock, True)
        b = evaluate(job, i, lock)
        if (
            a is None
            or any(
                a[k] != b[k]
                for k in (
                    "level",
                    "repeat",
                    "offered",
                    "seed",
                    "pattern",
                    "policy",
                    "cut",
                    "end",
                    "arguments",
                )
            )
            or b["warnings"]
            or b["audit"]["arc_count"] != len(edited.arcs)
        ):
            raise ValueError("Unmatched trials")
    return "complete"


def main(workers=2):
    import msvcrt

    OUT.mkdir(exist_ok=True)
    with (OUT / "queue.lock").open("a+b") as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        lock = lock_id()
        if lock != read(ROOT / "label_lock.json")["lock"]:
            raise ValueError("C1 protocol changed")
        verify_v1()
        file = OUT / "cohort.json"
        if not file.exists():
            save(file, dict(rows=selection(), lock=lock, code=d.sha(Path(__file__))))
        cohort = read(file)
        if cohort["lock"] != lock or cohort["code"] != d.sha(Path(__file__)):
            raise ValueError("Cohort drift")
        cases = cohort["rows"]
        progress = read(OUT / "status.json") if (OUT / "status.json").exists() else {}
        pending = [
            (r, o)
            for o in ("close", "add")
            for r in cases
            if progress.get(r["id"] + "-" + o) != "complete"
        ]
        # Stagger expensive cases and keep one job per parent.
        with ProcessPoolExecutor(workers) as pool:
            active = {}
            while active or pending:
                if time.time() >= FREEZE or (OUT / "PAUSE").exists():
                    pending.clear()
                available = free_gb()
                for r, op in pending.copy():
                    if len(active) >= workers:
                        break
                    k = r["id"]
                    heavy = r["kind"] == "full"
                    if any(k == j or (heavy and j.endswith("-full")) for j, _ in active.values()):
                        continue
                    cost = 2.1 if heavy else 0.8
                    if available < cost + 2:
                        continue
                    pending.remove((r, op))
                    active[pool.submit(run_edit, r, op, lock)] = (k, op)
                    available -= cost
                    print("started", k, op, flush=True)
                if not active:
                    if pending:
                        time.sleep(15)
                    continue
                ready, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for fut in ready:
                    k, op = active.pop(fut)
                    try:
                        progress[k + "-" + op] = fut.result()
                    except Exception as exc:
                        progress[k + "-" + op] = "held: " + repr(exc)
                    print(k, op, progress[k + "-" + op], flush=True)
                    save(OUT / "status.json", progress)


if __name__ == "__main__":
    main()
