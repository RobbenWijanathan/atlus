"""Outcome-blind feasibility bound. Only inspect conversion files inside sealed archives."""

import json
import time
import zipfile
from .r4p5_admit import ROOT, d, movements, network_digest


def check(folder):
    if (folder / "error.json").exists():
        return "generation quarantine"
    if not (folder / "record.json").exists():
        return "pending"
    archives = list(folder.glob("*.zip"))
    if len(archives) != 8:
        return "incomplete"
    nets = set()
    logs = set()
    for p in archives:
        with zipfile.ZipFile(p) as z:
            net = z.read("base.net.xml")
            nets.add(network_digest(net))
            logs.add(z.read("netconvert.log"))
    if len(nets) != 1:
        return "network drift"
    try:
        for log in logs:
            movements(net, log)
    except ValueError as err:
        return str(err)
    return "candidate"


def main():
    cache = {}
    while True:
        out = {}
        for role in ["calibration", "confirmation"]:
            rows = {}
            for name, km, *_ in json.loads((ROOT / role / "jobs.json").read_bytes()):
                folder = ROOT / "sealed" / role / name / str(km)
                if folder not in cache:
                    status = check(folder)
                    if status != "pending":
                        cache[folder] = status
                rows.setdefault(name, {})[str(km)] = cache.get(folder, "pending")
            out[role] = dict(
                cities=rows,
                candidates=sum("candidate" in v.values() for v in rows.values()),
                upper=sum(
                    any(x in ("candidate", "pending") for x in v.values()) for v in rows.values()
                ),
                pending=sum(list(v.values()).count("pending") for v in rows.values()),
            )
        tmp = ROOT / "coverage.tmp"
        tmp.write_text(json.dumps(out, indent=2))
        tmp.replace(ROOT / "coverage.json")
        print([(k, r["candidates"], r["upper"], r["pending"]) for k, r in out.items()], flush=True)
        if not any(v["pending"] for v in out.values()):
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
