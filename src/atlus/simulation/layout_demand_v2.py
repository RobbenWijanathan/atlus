"""Pair synthetic sibling demand, keep original proposals and write legal SUMO routes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .ann_v2_bundle import dump, sha
from .demand_v2 import Snapper
from .geometry import BANDS, propose, table
from .layout_networks_v2 import OUTPUT, graph, layouts
from .plan_inbound_v2 import REPORT, seed
from .policy_v2 import realize
from .prepare_v2 import write_routes
from .routing_v2 import Bank, Position, Trip, assign
from .snapshot_v2 import require
from .sumo_v2 import instruments

EDITS = ("parent", "shortcut", "removal", "reversal", "length")


def matched(snappers, stream, count=4000, limit=200000):
    """Same physical endpoints under all edits, with 500 m distance strata."""
    seq = [stream, list(BANDS).index("inbound")]
    order = np.random.default_rng(seq + [1]).permutation(6)
    bins = np.resize(order, count)
    quota = np.bincount(bins, minlength=6)
    pending = quota.copy()
    chunks = []
    for start in range(0, limit, 10000):
        block = int(np.random.SeedSequence([stream, start]).generate_state(1)[0])
        xy = propose("inbound", min(10000, limit - start), block, half=5000)
        snaps = [s.snap(xy) for s in snappers]
        positions = snaps[0][2]
        d = np.linalg.norm(positions[:, 0] - positions[:, 1], axis=1)
        good = (d >= 3000) & (d < 6000) & (np.linalg.norm(positions[:, 1], axis=1) <= 1000 + 1e-7)
        for _, _, points in snaps[1:]:
            good &= (abs(points - positions) <= 1e-7).all(axis=(1, 2))
        for i in np.flatnonzero(pending):
            idx = np.flatnonzero(good & (d >= 3000 + 500 * i) & (d < 3500 + 500 * i))[: pending[i]]
            slot = np.flatnonzero(bins == i)[quota[i] - pending[i] :][: len(idx)]
            pending[i] -= len(idx)
            if idx.size:
                chunks.append(
                    (
                        slot,
                        dict(
                            xy=xy[idx],
                            snapped=positions[idx],
                            roads=np.stack([s[0][idx] for s in snaps], axis=1),
                            offsets=np.stack([s[1][idx] for s in snaps], axis=1),
                            distance=d[idx],
                        ),
                    )
                )
        if not pending.any():
            break
    require(not pending.any(), "insufficient paired trip support " + str(pending))
    perm = np.argsort(np.concatenate([q for q, _ in chunks]))
    data = {key: np.concatenate([chunk[key] for _, chunk in chunks])[perm] for key in chunks[0][1]}
    data["times"] = np.random.default_rng(seq + [2]).integers(0, 3600, size=count)
    return data


def fixed_area(snappers, stream, count=4000):
    """Keep every original proposal, including failed access and newly served trips."""
    xy = propose("inbound", count, stream, half=5000)
    snaps = [s.snap(xy) for s in snappers]
    points = np.stack([s[2] for s in snaps], axis=1)
    walk = np.linalg.norm(points - xy[:, None], axis=-1)
    return dict(
        area_xy=xy,
        area_roads=np.stack([s[0] for s in snaps], axis=1),
        area_offsets=np.stack([s[1] for s in snaps], axis=1),
        area_walk_m=walk,
        area_times=np.random.default_rng([stream, 2]).integers(0, 3600, size=count),
    )


def create_banks(key, graphs, root):
    dest = root / "demand"
    hashes = [g.digest for g in graphs]
    if not dest.exists():
        snappers = [Snapper(g) for g in graphs]
        with TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp) / "demand"
            folder.mkdir()
            records = []
            for b in (1, 2):
                request, driver, area = [
                    seed("layout-01", key, k, b) for k in ("request", "driver", "area")
                ]
                values = matched(snappers, request)
                values.update(fixed_area(snappers, area))
                path = folder / f"bank{b}.npz"
                np.savez(path, **values)
                records.append(dict(request=request, driver=driver, area=area, sha256=sha(path)))
            dump(
                folder / "demand.json", dict(parent=key, edits=EDITS, graphs=hashes, banks=records)
            )
            folder.rename(dest)
    manifest = json.loads((dest / "demand.json").read_bytes())
    require(
        manifest["parent"] == key
        and manifest["graphs"] == hashes
        and manifest["edits"] == list(EDITS),
        "different drawings",
    )
    banks = []
    for b, info in enumerate(manifest["banks"], 1):
        path = dest / f"bank{b}.npz"
        require(sha(path) == info["sha256"], "changed endpoints")
        with np.load(path) as f:
            banks.append((info, dict(f)))
    return banks


def local_bank(g, values, col):
    ids = values["roads"][:, col]
    pos = values["offsets"][:, col]
    require(np.all(ids >= 0) and np.all(ids < len(g.roads)), "endpoint missing")
    return Bank(
        g.digest,
        tuple(
            Trip(Position(int(i), float(x)), Position(int(j), float(y)), float(d), int(t))
            for (i, j), (x, y), d, t in zip(ids, pos, values["distance"], values["times"])
        ),
    )


def prepare_sibling(g, col, banks, root):
    dest = root / EDITS[col] / "routes"
    dest.parent.mkdir(parents=True, exist_ok=True)
    bank_hashes = [meta["sha256"] for meta, _ in banks]
    if dest.exists():
        prior = json.loads((dest / "ready.json").read_bytes())
        require(prior["graph"] == g.digest and prior["banks"] == bank_hashes, "stale routes")
        for f, h in prior["files"].items():
            require(sha(dest / f) == h, "changed route " + f)
        return
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "routes"
        folder.mkdir()
        per_bank = [local_bank(g, x, col) for _, x in banks]
        merged = Bank(g.digest, tuple(t for bank in per_bank for t in bank.trips))
        offered = []
        for mask in ("A", "R"):
            policy = realize(g, "PF" + mask)
            ledger = assign(g, policy.movement_mask, merged)
            for b, (info, v) in enumerate(banks, 1):
                job = folder / f"{mask}{b}"
                job.mkdir()
                sub = type(ledger)(g.digest, ledger.routes[(b - 1) * 4000 : b * 4000])
                lost = write_routes(g, policy, per_bank[b - 1], sub, job)
                instruments(job, info["driver"], 4000)
                area = (v["area_roads"] >= 0).all(2)
                offered.append(
                    dict(
                        mask=mask,
                        bank=b,
                        driver_seed=info["driver"],
                        no_path=lost,
                        area_served=int(area[:, col].sum()),
                        lost_access=int((area[:, 0] & ~area[:, col]).sum()),
                        new_access=int((~area[:, 0] & area[:, col]).sum()),
                    )
                )
        files = {f.relative_to(folder).as_posix(): sha(f) for f in folder.glob("*/*")}
        require(len(files) == 16, "missing demand file")
        dump(
            folder / "ready.json",
            dict(graph=g.digest, banks=bank_hashes, panels=offered, files=files),
        )
        folder.rename(dest)


def build(rows):
    key = rows[0]["parent"]
    root = OUTPUT / key
    root.mkdir(parents=True, exist_ok=True)
    try:
        graphs = [graph(next(r for r in rows if r["edit"] == edit)) for edit in EDITS]
        banks = create_banks(key, graphs, root)
        for i, g in enumerate(graphs):
            prepare_sibling(g, i, banks, root)
        return key, ""
    except Exception as exc:
        return key, repr(exc)


def report(rows):
    results = []
    for row in rows:
        folder = OUTPUT / row["parent"] / row["edit"] / "routes"
        path = folder / "ready.json"
        if path.is_file():
            meta = json.loads(path.read_bytes())
            require(meta["graph"] == row["graph"], "graph mismatch")
            results.extend(
                dict(
                    parent=row["parent"],
                    edit=row["edit"],
                    role=row["role"],
                    graph=row["graph"],
                    **r,
                )
                for r in meta["panels"]
            )
    if results:
        table(REPORT / "ann_v2_layout_routes.csv", results)
    print("route sets", len(results), "of", len(rows) * 4, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    rows = layouts()
    failures = []
    if args.workers:
        keys = sorted({r["parent"] for r in rows}, key=lambda k: seed("stage", k))
        with ProcessPoolExecutor(args.workers) as pool:
            for i, (k, error) in enumerate(
                pool.map(build, [[r for r in rows if r["parent"] == k] for k in keys]), 1
            ):
                if error:
                    failures.append((k, error))
                    print(k, error, flush=True)
                if i % 6 == 0:
                    print(i, "of 72 parents, failures", len(failures), flush=True)
    report(rows)
    if failures:
        raise SystemExit(1)
