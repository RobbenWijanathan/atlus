"""Create paired inputs from development graphs. No traffic outcomes computed here."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import csv
import hashlib
import io
import json
import zipfile
import numpy as np
from .phase6_campaign import freeze, read, sha, OUT as A, REPORT
from .phase6_audit import audit_turns, network_digest, inventory, d
from .phase6_replay import lengths
from .r4_3d_run import prepare, sample, Domain, horizon, route_check, digest, settings
from .r4_3f_radius import network
from .experiment import binary

OUT = A.parent / "r4p6d"
ARM = "radius6"
BASE = "baseline"
OLD = (4200101, 4200102)


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def geometry(raw):
    net = ET.fromstring(raw)
    old, new, via, _ = lengths(net)
    permitted = {
        (e.get("from"), e.get("to")): e.get("state")
        for e in net.findall("connection")
        if not e.get("from").startswith(":")
    }
    internal = {
        l.get("id"): float(l.get("speed"))
        for e in net.findall("edge")
        if e.get("from") is None
        for l in e.findall("lane")
    }
    return old, new, via, permitted, internal


def contrast(a, b):
    old, x, u, p, s = geometry(a)
    other, y, v, q, t = geometry(b)
    check(old == other and u.keys() == v.keys() and p.keys() == q.keys(), "Road or movement drift")
    result = {}
    for key, z, w in [("external", x, y), ("connector", u, v), ("turn_speed", s, t)]:
        result[key] = dict(
            mean=[float(np.mean(list(m.values()))) for m in [z, w]], n=[len(z), len(w)]
        )
        if key != "turn_speed":
            result[key]["changed"] = sum(abs(z[i] - w[i]) > 0.001 for i in z)
    result.update(
        short=[sum(value < 0.21 for value in m.values()) for m in (x, y)],
        state_changes=sum(p[k] != q[k] for k in p),
    )
    return result


def request_key(rows):
    return [
        (
            int(r["id"]),
            int(r["stratum"]),
            *(
                float(r[k])
                for k in ("distance", "scheduled", "speed_factor", "x0", "y0", "x1", "y1")
            ),
        )
        for r in rows
    ]


def write(folder, tag, net, drivers, ledger, spec):
    path = folder / (tag + ".zip")
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        for name, val in [
            ("base.net.xml", net),
            ("drivers.xml", drivers),
            ("ledger.csv", ledger),
            ("result.json", json.dumps(spec, sort_keys=True)),
        ]:
            z.writestr(
                zipfile.ZipInfo(name), val, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1
            )
    if path.exists():
        check(sha(tmp) == sha(path), "Input drift")
    tmp.replace(path)
    return dict(
        path=str(path),
        digest=sha(path),
        seed=spec["seed"],
        load=spec["offered"],
        graph=spec["graph"],
    )


def build(item):
    idx, r, meta, sources = item
    folder = OUT / "inputs" / r["key"]
    folder.mkdir(parents=True, exist_ok=True)
    km = float(r["width"])
    g, _ = d.connected(list(d.roads(meta)), km)
    scenario = next(d.scenarios(g))
    check(scenario.rule == "PFA" and g.digest == sources[0]["graph"], "Graph")
    cfg = digest(settings(scenario.policy))
    jobs = []
    info = dict(key=r["key"], city=r["group"], width=km, graph=g.digest, jobs=jobs)
    original = Path(sources[0]["path"])
    with zipfile.ZipFile(original) as z:
        base = z.read("base.net.xml")
        template = json.loads(z.read("result.json"))
    check(template["controls"] == cfg, "Controls")
    alt = None
    with TemporaryDirectory(dir=folder) as tmp:
        wd = Path(tmp)
        try:
            network(scenario, wd)
            raw = (wd / "base.net.xml").read_bytes()
            log = (wd / "netconvert.log").read_bytes()
            (folder / "netconvert.log").write_bytes(log)
            audit_turns(g, ET.fromstring(raw), log)
            info["geometry"] = contrast(base, raw)
            alt = b"<net " + raw.split(b"<net ", 1)[1]
        except ValueError as ex:
            info["excluded"] = str(ex)

    def add(seed, n, raw, arm):
        jobs.append(dict(**raw, key=r["key"], arm=arm, cohort="old" if seed in OLD else "fresh"))

    if alt is not None:
        for j in sources:
            path = Path(j["path"])
            check(sha(path) == j["digest"], "Source digest")
            with zipfile.ZipFile(path) as z:
                check(
                    network_digest(z.read("base.net.xml")) == network_digest(base), "Network drift"
                )
                spec = json.loads(z.read("result.json"))
                drivers = z.read("drivers.xml")
                route_check(drivers, g, scenario.policy)
                check(
                    spec["controls"] == cfg
                    and spec["seed"] == j["seed"]
                    and spec["offered"] == j["load"],
                    "Archive metadata",
                )
                spec = {
                    k: spec[k]
                    for k in (
                        "arguments",
                        "horizon",
                        "driver",
                        "graph",
                        "offered",
                        "seed",
                        "controls",
                    )
                }
                job = write(folder, "old-" + j["digest"], alt, drivers, z.read("ledger.csv"), spec)
                add(j["seed"], j["load"], job, ARM)
    for seed in range(6400001 + 10 * idx, 6400005 + 10 * idx):
        offers = sample(Domain.square(km), "inbound", seed, 2000)
        with TemporaryDirectory(dir=folder) as tmp:
            wd = Path(tmp)
            rows, details = prepare(g, offers, 500, scenario.policy, wd)
            check(
                details
                and network_digest((wd / "base.net.xml").read_bytes()) == network_digest(base),
                "Fresh network",
            )
            drivers = ET.parse(wd / "drivers.xml").getroot()
        for row in rows:
            if row["status"] == "pending":
                row["status"] = "unfinished"
        for n in [2000, 125]:
            ref = offers if n == 2000 else sample(Domain.square(km), "inbound", seed, n)
            check(ref.driver == offers.driver, "Driver")
            np.testing.assert_allclose(
                np.array(request_key(rows[:n])),
                np.column_stack(
                    (
                        np.arange(n),
                        ref.strata,
                        ref.metres,
                        ref.scheduled,
                        ref.speeds,
                        ref.xy.reshape(n, 4),
                    )
                ),
                rtol=0,
                atol=1e-8,
            )
            for vehicle in list(drivers):
                if int(vehicle.get("id")) >= n:
                    drivers.remove(vehicle)
            xml = ET.tostring(drivers, encoding="utf-8")
            route_check(xml, g, scenario.policy)
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows[:n])
            args = template["arguments"].copy()
            cut = horizon(ref)
            args[args.index("--seed") + 1] = str(ref.driver)
            args[args.index("--end") + 1] = str(cut)
            spec = dict(
                seed=seed,
                driver=ref.driver,
                graph=g.digest,
                controls=cfg,
                offered=n,
                horizon=cut,
                arguments=args,
            )
            for arm, net in ((BASE, base), (ARM, alt)):
                if net is not None:
                    add(
                        seed,
                        n,
                        write(folder, f"{arm}-{seed}-{n}", net, xml, buf.getvalue(), spec),
                        arm,
                    )
    freeze(folder / "plan.json", info)
    return info


def main():
    OUT.mkdir(exist_ok=True)
    files = [
        Path(__file__),
        REPORT / "r4_phase6d_protocol.md",
        A / "release.json",
        A / "panel/index.json",
        A / "manifest.json",
        A / "verified.json",
        binary("sumo"),
        binary("netconvert"),
    ]
    files.extend(
        Path(__file__).with_name(k + ".py")
        for k in (
            "r4_3f_radius",
            "r4_3c_corrected",
            "net_v2",
            "phase6_replay",
            "phase6_verify",
            "phase6_audit",
            "r4_demand",
            "r4_score",
            "r4d_transfer",
            "experiment",
        )
    )
    freeze(OUT / "input_lock.json", {str(x): sha(x) for x in files})
    for k, h in read(A / "lock.json").items():
        check(sha(Path(k)) == h, "Phase 6A drift " + k)
    meta = {m["city"]: m for m in inventory() if m["role"] == "development"}
    rows = sorted(
        [r for r in read(A / "panel/index.json")["rows"] if r["real"]],
        key=lambda r: (r["group"], r["width"]),
    )
    check(len(rows) == 57 and len({r["group"] for r in rows}) == 32, "Development cohort")
    jobs = {j["digest"]: j for j in read(A / "manifest.json")["jobs"] if j["real"]}
    items = [
        (i, r, meta[r["group"]], [jobs[h] for load in r["bank_ids"] for h in load])
        for i, r in enumerate(rows)
    ]
    with ProcessPoolExecutor(5) as pool:
        pending = {pool.submit(build, item): item[1]["group"] for item in items}
        results = []
        for fut in as_completed(pending):
            try:
                info = fut.result()
            except Exception:
                for x in pending:
                    x.cancel()
                print("Input failure", pending[fut], flush=True)
                raise
            results.append(info)
            print(
                len(results),
                info["city"],
                info["width"],
                len(info["jobs"]),
                info.get("excluded", ""),
                flush=True,
            )
    freeze(OUT / "manifest.json", sorted(results, key=lambda x: x["key"]))


if __name__ == "__main__":
    main()
