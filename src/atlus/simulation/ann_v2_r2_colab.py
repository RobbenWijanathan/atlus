"""Stage R2 locally, dispatch with the existing secure CLI, evaluate returns locally."""

import csv
import json
import lzma
from pathlib import Path
import shutil
import sys
import zipfile

if __package__:
    from .ann_v2_r1_cli import digest, retry_connection, verify
else:
    sys.path.insert(0, "/job")
    from transport import digest, retry_connection, verify


def check_archive(path, task, spec):
    verify(path, spec, 1)
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(
            ["experiment.json"] + [task + "/" + k for k in ("fit.json", "resume.pt", "oof.npz")]
        ):
            raise ValueError("Unexpected R2 archive contents")
        meta = json.loads(z.read(task + "/fit.json"))
        if meta["identity"]["kind"] not in ("r2_10", "r2_01", "r2_11"):
            raise ValueError("Unplanned cell")


def remaining(root, plan):
    pending = []
    for task in plan["jobs"]:
        path = root / (task + ".zip")
        if not path.exists():
            pending.append(task)
            continue
        if digest(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("Changed return " + task)
        check_archive(path, task, plan["experiment"])
    return pending


def stage():
    from .ann_v2_bundle import dump, open_bundle
    from .ann_v2_r2_reference import ROOT, REPORT, DATA
    from .ann_v2_r2_train import experiment, jobs, key, MODULES

    rows = open_bundle(DATA)
    assets = ROOT / "r2"
    job = assets / "transfer"
    job.mkdir(parents=True, exist_ok=True)
    (assets / "returned").mkdir(exist_ok=True)
    design = REPORT / "ann_v2_r2_design.json"
    reference = json.loads((assets / "reference.json").read_bytes())
    if digest(design) != reference["design"]:
        raise ValueError("Design differs from replay")
    shutil.copyfile(design, assets / "ann_v2_r2_design.json")
    with (REPORT / "ann_v2_failures_r1_maps.csv").open() as f:
        exposure = {r["city"]: float(r["b1_hot"]) for r in csv.DictReader(f)}
    if set(exposure) != {r["city"] for r in rows} or not all(
        0 <= x <= 1 for x in exposure.values()
    ):
        raise ValueError("Different exposure cohort")
    dump(assets / "exposure.json", exposure)
    spec = experiment(DATA, assets)
    if (job / "plan.json").exists() and any((assets / "returned").glob("*.zip")):
        if json.loads((job / "plan.json").read_bytes())["experiment"] != spec:
            raise ValueError("Preserve existing R2 experiment")
    archive = assets / "r2.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(DATA / "manifest.json", "data/manifest.json")
        for r in rows:
            for leaf in ("x.npz", "y.npz"):
                z.write(DATA / r["city"] / leaf, "data/" + r["city"] + "/" + leaf)
        for name in MODULES:
            z.write(Path(__file__).with_name(name + ".py"), "v2/" + name + ".py")
        z.writestr("v2/__init__.py", "")
        for name in ("reference.json", "reference.npz", "ann_v2_r2_design.json", "exposure.json"):
            z.write(assets / name, "assets/" + name)
    pieces = []
    # The NPZ files repeat byte-identical road arrays across policies. A large
    # dictionary can reuse those bytes without changing any input fingerprints.
    compressed = assets / "r2.zip.xz"
    with archive.open("rb") as src, lzma.open(compressed, "wb", preset=3) as stream:
        shutil.copyfileobj(src, stream)
    with compressed.open("rb") as f:
        while part := f.read(6 * 1024**2):
            name = f"r2part{len(pieces):03d}.bin"
            (job / name).write_bytes(part)
            pieces.append(name)
    prefix = f"""from pathlib import Path
import hashlib, json, lzma, shutil, sys, zipfile
import torch
parts={pieces!r}
root=next(p for p in (Path('/content'),Path.cwd(),Path('/')) if (p/parts[0]).is_file())
base=Path('/content/atlus-r2')
base.mkdir(exist_ok=True)
archive=base/'r2.zip'
with (base/'r2.zip.xz').open('wb') as w:
    for part in parts:
        with (root/part).open('rb') as f:
            shutil.copyfileobj(f,w)
with lzma.open(base/'r2.zip.xz','rb') as src, archive.open('wb') as w:
    shutil.copyfileobj(src,w)
def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
if checksum(archive)!={digest(archive)!r}:
    raise ValueError('Damaged transfer')
with zipfile.ZipFile(archive) as z:
    z.extractall(base)
sys.path.insert(0,str(base))
for module in list(sys.modules):
    if module=='v2' or module.startswith('v2.'):
        del sys.modules[module]
for symbol in ('ds','cache'):
    globals().pop(symbol,None)
from v2.ann_v2_r2_train import setup,fit
ds,cache,out,spec=setup(base/'data',base/'assets',base/'results')
if spec!={spec!r}:
    raise ValueError('Unexpected R2 environment')
(root/'r2-ready.json').write_text(json.dumps(spec))
"""
    import inspect
    from .ann_v2_r2_resume import atomic_json, remote_queue

    tasks = [key(*j) for j in jobs()]
    script = prefix + inspect.getsource(atomic_json) + inspect.getsource(remote_queue)
    script += f"""
digest = checksum
grid = {dict(zip(tasks, jobs()))!r}
def train_one(task,save):
    fit(ds,cache,out,spec,*grid[task],on_checkpoint=save)
remote_queue(root,out,spec,tasks,train_one,restore)
"""
    (job / "queue.py").write_text(script, encoding="utf8")
    shutil.copyfile(Path(__file__).with_name("ann_v2_r1_cli.py"), job / "transport.py")
    shutil.copyfile(Path(__file__).with_name("ann_v2_r2_resume.py"), job / "resume.py")
    shutil.copyfile(__file__, job / "run.py")
    files = pieces + ["queue.py", "transport.py", "run.py", "resume.py"]
    dump(
        job / "plan.json",
        dict(experiment=spec, jobs=tasks, parts=pieces, hashes={f: digest(job / f) for f in files}),
    )
    print("Staged", len(tasks), "jobs")


def run():
    job, root = Path("/job"), Path("/returned")
    plan = json.loads((job / "plan.json").read_bytes())
    if any(digest(job / k) != v for k, v in plan["hashes"].items()):
        raise ValueError("Modified transfer")
    queue = remaining(root, plan)
    if not queue:
        print("All fits already saved")
        return
    from resume import dispatch

    dispatch(job, root, plan, queue, check_archive, remaining)


def evaluate_returns():
    from .ann_v2_bundle import dump
    from .ann_v2_r2_reference import ROOT, DATA
    from .ann_v2_r2_train import experiment, jobs, key
    from .ann_v2_r2_evaluate import evaluate

    a = ROOT / "r2"
    plan = json.loads((a / "transfer/plan.json").read_bytes())
    if (
        plan["experiment"] != experiment(DATA, a)
        or plan["jobs"] != [key(*j) for j in jobs()]
        or remaining(a / "returned", plan)
    ):
        raise ValueError("Missing or incompatible fits")
    out = a / "development"
    out.mkdir(exist_ok=True)
    dump(out / "experiment.json", plan["experiment"])
    for task in plan["jobs"]:
        with zipfile.ZipFile(a / "returned" / (task + ".zip")) as z:
            z.extractall(out, [p for p in z.namelist() if p.startswith(task + "/")])
    evaluate(DATA, a, out)


if __name__ == "__main__":
    if not __package__:
        run()
    elif sys.argv[1:] == ["stage"]:
        stage()
    elif sys.argv[1:] == ["evaluate"]:
        evaluate_returns()
    else:
        raise SystemExit("Expected stage or evaluate")
