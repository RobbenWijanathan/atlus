"""Freeze a paired routing branch on the existing C1.2 snapshot; no milestone dispatch."""

import sys
import numpy as np
from .c1_audit import OUT, Path, read, sha, save
from .c1_audit_routes import CACHE, panel
from .c1_campaign import BASE, check_parents, stage, verify
from .c1_compare import compare

JOB = OUT / "anchor200"
CONTROL = BASE / "fit-200"


def setup():
    from .c1_continue import initialize

    snapshot, rows = panel()
    control = read(CONTROL / "assignment.json")
    old = read(BASE / "fit-100/assignment.json")
    orig = Path(control["panel"])
    branch = orig.with_name(orig.name + "-audit-anchor")
    doc = read(orig / "panel.json")
    values = {
        r["id"]: np.mean(read(CACHE / (r["id"] + ".json"))["banks"], axis=0)[:2].tolist()
        for r in rows
    }
    doc["anchor"] = dict(
        values=values, implementation=sha(Path(__file__).with_name("c1_anchor.py"))
    )
    branch.mkdir(exist_ok=True)
    job = JOB / "assignment.json"
    JOB.mkdir(exist_ok=True)
    file = branch / "panel.json"
    if file.exists() and doc != read(file):
        raise ValueError("Changed routing inputs")
    save(file, doc)
    initialize(old["panel"], branch, old["local"], JOB / "C-71", "C", audit_intervention=True)
    initial = initialize(
        old["panel"],
        branch,
        Path(old["remote"]) / "returned/G-71",
        JOB / "graph_initial",
        "G",
        audit_intervention=True,
    )
    check_parents(control, JOB)
    remote = Path(read(job)["remote"]) if job.exists() else stage(branch, "G", restore=initial)
    a = dict(
        snapshot=str(snapshot),
        panel=str(branch),
        digest=sha(file),
        seed=71,
        local=str(JOB / "C-71"),
        remote=str(remote),
    )
    if job.exists() and read(job) != a:
        raise ValueError("Assignment drift")
    save(job, a)
    print(remote.name)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "setup":
        setup()
    elif cmd == "local":
        from .c1_anchor import Dataset, fit

        a = read(JOB / "assignment.json")
        fit(Dataset(a["panel"]), "C", 71, a["local"])
    elif cmd == "verify":
        a = read(JOB / "assignment.json")
        c = read(CONTROL / "assignment.json")
        check_parents(c, JOB, Path(a["remote"]) / "returned/G-71")
        assert (
            read(Path(a["panel"]) / "panel.json")["records"]
            == read(Path(c["panel"]) / "panel.json")["records"]
        )
        verify(a, JOB)
        result = compare(CONTROL, JOB)
        for name in ("C", "G"):
            print(name, result[name]["matched"]["real"])
    else:
        raise ValueError(cmd)
