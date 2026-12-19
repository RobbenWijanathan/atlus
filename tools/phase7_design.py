"""Development-only Phase 7 feasibility audit. Run from repository root with the project Python."""
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

A = Path("dataset/outputs/r4p6a")
D = A.parent / "r4p6d"
REPORT = Path("dataset/reports/mobility_data_pilot")
TIMES = set(range(600, 4201, 600))


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def loop_support(row, n, used, turns, chains, frames):
    # One entry per stable cycle vehicle at the final snapshot, no inferred connector mapping.
    result = []
    for h in row["bank_ids"][1]:
        if h not in chains:
            continue
        p = A.parent/"r4p6c/diagnosis"/(h+".xml")
        require(sha(p) == frames[h], "snapshot")
        frame = ET.parse(p).getroot()[-1]
        vehicles = {v.get("id"): v for v in frame}
        with ZipFile(A/"banks"/(h+".zip")) as z:
            routes = {v.get("id"): v.find("route").get("edges").split()
                      for v in ET.fromstring(z.read("drivers.xml")).findall("vehicle")}
        for gap in ("3", "10", "25"):
            for cycle in chains[h][gap]["stable"]:
                counts = dict(internal=0, ambiguous=0, final=0, missing=0, supported=0)
                for i in cycle["ids"]:
                    lane = vehicles[i].get("lane")
                    path = routes[i]
                    if lane.startswith(":"):
                        counts["internal"] += 1
                        continue
                    name = lane.rsplit("_", 1)[0]
                    require(name in path, "lane outside route")
                    if path.count(name) > 1:
                        counts["ambiguous"] += 1
                    elif path[-1] == name:
                        counts["final"] += 1
                    else:
                        k = int(name[1:])*n + int(path[path.index(name)+1][1:])
                        require(k in turns, "illegal movement")
                        counts["supported" if k in used else "missing"] += 1
                require(sum(counts.values()) == cycle["size"], "cycle")
                result.append(dict(bank=h, gap=gap, **counts))
    return result


def routes(row, hashes, chains, frames, loops):
    key = row["key"]
    p = (A.parent / "r4d" / row["group"] / str(row["width"]) / "2000.npz"
         if row["real"] else A.parent / "r4b/features" / (key + ".npz"))
    require(sha(p) == hashes[key], key)
    with np.load(p) as z:
        path, off, dist, arc, src, dst, flow, edge = (
            z[k] for k in ("path", "offsets", "dist", "arc", "src", "dst", "flow", "edge"))
    n = len(arc)
    require(len(off) == 2049 and off[0] == 0 and off[-1] == len(path) == len(dist)
            and np.all(np.diff(off) >= 0) and np.all((path >= 0) & (path < n))
            and np.all((dist >= -1e-6) & (dist <= arc[path, 0] + 1e-5)), key)
    owner = np.repeat(np.arange(2048), np.diff(off))
    mask = owner[1:] == owner[:-1]
    keys = src.astype("i8") * n + dst
    order = keys.argsort()
    travel = (path[:-1].astype("i8") * n + path[1:])[mask]
    pick = order[np.searchsorted(keys[order], travel)]
    require(len(np.unique(keys)) == len(keys) and np.array_equal(keys[pick], travel), key)
    half = owner[:-1][mask] < 1024
    a, b = [np.bincount(pick[m], minlength=len(src)) for m in (half, ~half)]
    np.testing.assert_allclose(flow, np.bincount(path, minlength=n)*2000/2048)
    np.testing.assert_allclose(edge[:, 6], (a+b)*2000/2048)
    used = a+b > 0
    if row["real"] and row["stall_frequency"]:
        loops.extend(loop_support(row, n, set(keys[used]), set(keys), chains, frames))
    graph = csr_matrix((np.ones(used.sum()), (src[used], dst[used])), shape=(n, n))
    _, cc = connected_components(graph, directed=True, connection="strong")
    cycle = used & (cc[src] == cc[dst])
    return dict(roads=n, turns=len(src), active=int(used.sum()), visits=len(path),
                nonempty=int((np.diff(off) > 0).sum()), cycle=bool(cycle.any()),
                within_cycle=int((a+b)[cycle].sum()), moves=len(pick),
                one_half=int((a+b)[(a == 0) | (b == 0)].sum()),
                short_visits=int((arc[path, 0] < 7.5).sum()))


def check_bank(h, score, root=A):
    p = root / "banks" / (h + ".zip")
    require(sha(p) == score["sha"] and score["load"] == 2000, h)
    with ZipFile(p) as z:
        steps = ET.fromstring(z.read("summary.xml")).findall("step")
    seen = set()
    for x in steps:
        t = float(x.get("time"))
        if t in TIMES:
            running, waiting, halted, inserted, ended = (
                int(x.get(k)) for k in ("running", "waiting", "halting", "inserted", "ended"))
            require(t not in seen and 0 <= halted <= running == inserted-ended
                    and waiting >= 0 and waiting + inserted <= 2000, h)
            seen.add(t)
    require(seen == TIMES, h)
    return score["state"] == "standstill"


def describe(rows, fresh):
    counts = [r["audit"] for r in rows]
    out = dict(drawings=len(rows), groups=len({r["group"] for r in rows}),
               sums={k: sum(x[k] for x in counts) for k in counts[0]},
               maxima={k: max(x[k] for x in counts) for k in ("roads", "turns", "active", "visits")})
    for label, value in (("original", lambda r: r["stalls"]), ("fresh", lambda r: fresh[r["key"]]),
                         ("combined", lambda r: r["stalls"] + fresh[r["key"]])):
        if label != "original" and not rows[0]["real"]:
            continue
        out[label] = {}
        for f, role in [(-1, "all")] + [(i, j) for i in range(3) for j in ("fit", "stop", "assess")]:
            subset = [r for r in rows if f == -1 or r["roles"][f] == role]
            pos = [r for r in subset if any(value(r))]
            out[label][str(f+1)+role] = dict(groups=len({r["group"] for r in subset}),
                positive_groups=len({r["group"] for r in pos}), positive_drawings=len(pos),
                stalls=sum(sum(value(r)) for r in subset), runs=sum(len(value(r)) for r in subset),
                positives_without_cycle=sum(not r["audit"]["cycle"] for r in pos))
    return out


def main():
    inputs = [A/"panel/index.json", A/"verified.json", A/"phase6b_static_hashes.json", D/"profiles.json",
              D/"manifest.json", D/"verified.json"]
    inputs.extend(A.parent/"r4p6c/diagnosis"/p for p in ("chains.json", "frames.json"))
    panel, scores, hashes, profiles, manifest, results, cases, frames = map(read, inputs)
    chains = {r["bank"]: r for r in cases}
    loops = []
    release = read(REPORT/"r4_phase6b_evidence.json")
    require(sha(inputs[2]) == release["cache_manifest"], "cache")
    require(sha(A/"development.zip") == release["archive"], "release")
    with ZipFile(A/"development.zip") as bundle:
        require(panel == json.loads(bundle.read("panel/index.json")) and
                scores == json.loads(bundle.read("verified.json")), "original ledgers")
    fresh = {r["key"]: [x[5] for x in r["freshbaseline"]] for r in profiles if "freshbaseline" in r}
    rows = [r for r in panel["rows"] if r["profile"]]
    require(len(rows) == len({r["key"] for r in rows}) == 519 and len(fresh) == 57
            and set(fresh) == {r["key"] for r in rows if r["real"]}
            and all(len(x) == 4 and set(x) <= {0, 1} for x in fresh.values()), "panel")
    require(sha(inputs[5]) == "4a68599e312c293144fb6950f4e87f5012ba725b03b199a0dd9f7dbc57dd6646",
            "6D release")
    require({r["key"] for r in manifest} == set(fresh) and len(manifest) == len(fresh), "manifest")
    seeds = set()
    additional = set()
    for r in manifest:
        jobs = sorted((j for j in r["jobs"] if j["arm"] == "baseline" and
                       j["cohort"] == "fresh" and j["load"] == 2000), key=lambda j: j["seed"])
        low = {j["seed"]: j for j in r["jobs"] if j["arm"] == "baseline" and
               j["cohort"] == "fresh" and j["load"] == 125}
        require(len(low) == len(jobs) == 4, "fresh pairs")
        checked = []
        for j in jobs:
            h = j["digest"]
            companion = low[j["seed"]]
            other = companion["digest"]
            record = results["good"][other]
            require(companion["key"] == r["key"] and record["load"] == 125
                    and record["seed"] == j["seed"] and sha(D/"banks"/(other+".zip")) == record["sha"],
                    "low load companion")
            additional.update((h, other))
            score = results["good"][h]
            require(j["key"] == r["key"] and score["seed"] == j["seed"]
                    and j["seed"] not in seeds, "fresh job")
            seeds.add(j["seed"])
            checked.append(check_bank(h, score, D))
        require(checked == fresh[r["key"]], r["key"])
    require(len(scores) == 3288 and len(additional) == 456 and additional.isdisjoint(scores), "release size")
    require(set(chains) == set(frames) == {h for r in rows if r["real"] for h in r["bank_ids"][1]
                                           if scores[h]["state"] == "standstill"}, "cycle coverage")
    groups = {}
    for r in rows:
        require(r["rule"] == "PFA" and r["work"] == "inbound" and r["rate"] == 2000
                and r["roles"].count("assess") == 1
                and groups.setdefault((r["real"], r["group"]), r["roles"]) == r["roles"], "split")
        r["audit"] = routes(r, hashes, chains, frames, loops)
        r["stalls"] = [check_bank(h, scores[h]) for h in r["bank_ids"][1]]
        np.testing.assert_allclose(np.mean(r["stalls"]), r["stall_frequency"])
    output = dict(inputs={str(p): sha(p) for p in inputs}, times=sorted(TIMES),
                  original_records=len(scores), added_records=len(additional))
    output["cycles"] = loops
    for real, name in [(True, "real"), (False, "synthetic")]:
        result = describe([r for r in rows if r["real"] == real], fresh)
        print(name, result["sums"], result["maxima"], flush=True)
        output[name] = result
    (REPORT/"r4_phase7_evidence.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
