"""R3 host package and headless transfer. No interactive authorization."""

import hashlib
import json
import lzma
from pathlib import Path
import shutil
import sys
import zipfile

BASE = Path("dataset/outputs/colab-v2/r3")
DATA = Path("dataset/outputs/simulation/catalog/ann_inbound_r1")
REPORT = Path("dataset/reports/mobility_data_pilot")
SRC = Path(__file__).parent
MODULES = (
    "ann_v2_models",
    "ann_v2_raster",
    "ann_v2_fast",
    "ann_v2_train",
    "ann_v2_bundle",
    "evaluate_v2",
    "ann_v2_r3_models",
    "ann_v2_r3_inputs",
    "ann_v2_r3_train",
    "ann_v2_r3_gpu",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack_data():
    from .ann_v2_bundle import open_bundle

    rows = open_bundle(DATA)
    root = BASE / "transfer"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        raise ValueError("Preserve the staged plan")
    path = BASE / "inputs.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.write(DATA / "manifest.json", "data/manifest.json")
        for row in rows:
            for leaf in ("x.npz", "y.npz"):
                z.write(DATA / row["city"] / leaf, "data/" + row["city"] + "/" + leaf)
    with path.open("rb") as src, lzma.open(BASE / "inputs.xz", "wb", preset=3) as stream:
        shutil.copyfileobj(src, stream)
    parts = []
    with (BASE / "inputs.xz").open("rb") as f:
        while part := f.read(6 * 1024**2):
            name = f"r3part{len(parts):03d}.bin"
            (root / name).write_bytes(part)
            parts.append(name)
    (BASE / "data.json").write_text(json.dumps(dict(parts=parts, archive=digest(path))))
    print("Packed", len(rows), "development maps into", len(parts), "parts")


def stage():
    from .ann_v2_r3_gpu import grid
    from .ann_v2_bundle import dump
    from .evaluate_v2 import metrics
    import numpy as np

    info = json.loads((BASE / "data.json").read_bytes())
    job = BASE / "transfer"
    if (job / "plan.json").exists():
        raise ValueError("R3 already staged, use Run")
    (BASE / "returned").mkdir(exist_ok=True)
    design = REPORT / "ann_v2_r3_design.json"
    config = json.loads(design.read_bytes())
    ref = BASE.parent / "r2/reference.npz"
    paths = dict(
        manifest=DATA / "manifest.json",
        registry=REPORT / "ann_split_v1.csv",
        r1_reference=ref,
        r1_results=REPORT / "ann_v2_results_r1.json",
    )
    if {k: digest(v) for k, v in paths.items()} != config["sha256"]:
        raise ValueError("Changed R1 input")
    rows = json.loads(paths["manifest"].read_bytes())["rows"]
    labels = np.stack([np.load(DATA / r["city"] / "y.npz")["labels"] for r in rows])
    with np.load(ref) as z:
        scores = {
            k: metrics(labels, z[k].astype(float).mean(0), [r["group"] for r in rows])[0][
                "high_rmse"
            ]
            for k in ("trees", "cnn")
        }
    np.testing.assert_allclose([scores["trees"], scores["cnn"]], [10.504124, 10.994484], atol=1e-5)
    code = job / "r3code.zip"
    with zipfile.ZipFile(code, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("v2/__init__.py", "")
        for name in MODULES:
            z.write(SRC / (name + ".py"), "v2/" + name + ".py")
    spec = dict(
        revision="r3-matched-01",
        manifest=config["sha256"]["manifest"],
        code=digest(code),
        design=digest(design),
        epochs=100,
        threshold=scores["trees"] * 0.9,
        parameters={k: v["expected_parameters"] for k, v in config["candidates"].items()},
    )
    script = f"""from pathlib import Path
import json, sys, lzma, hashlib, shutil, zipfile
parts={info["parts"]!r}
spec={spec!r}
root=next(p for p in (Path('/content'),Path.cwd(),Path('/')) if (p/parts[0]).is_file())
base=Path('/content/atlus-r3')
base.mkdir(exist_ok=True)
def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
with (base/'input.xz').open('wb') as stream:
    for part in parts:
        with (root/part).open('rb') as f:
            shutil.copyfileobj(f,stream)
with lzma.open(base/'input.xz','rb') as src,(base/'input.zip').open('wb') as dest:
    shutil.copyfileobj(src,dest)
for path,expected in [(base/'input.zip',{info["archive"]!r}),(root/'r3code.zip',spec['code'])]:
    if checksum(path)!=expected:
        raise ValueError('Transfer digest mismatch')
    with zipfile.ZipFile(path) as z:
        z.extractall(base)
sys.path.insert(0,str(base))
for name in list(sys.modules):
    if name=='v2' or name.startswith('v2.'):
        del sys.modules[name]
from v2.ann_v2_r3_gpu import campaign
campaign(root,base,spec,tasks,restore,prior)
"""
    (job / "queue.py").write_text(script, encoding="utf8")
    for src, dst in [
        ("ann_v2_r2_resume.py", "resume.py"),
        ("ann_v2_r1_cli.py", "transport.py"),
        ("ann_v2_r3_colab.py", "run.py"),
    ]:
        shutil.copyfile(SRC / src, job / dst)
    pieces = info["parts"] + [code.name]
    names = pieces + ["queue.py", "resume.py", "transport.py", "run.py"]
    dump(
        job / "plan.json",
        dict(
            experiment=spec,
            jobs=list(grid()),
            parts=pieces,
            hashes={n: digest(job / n) for n in names},
        ),
    )
    print(scores, "Staged", len(grid()), "R3 fits", flush=True)


def check(path, task, spec):
    if __package__:
        from .ann_v2_r1_cli import verify
    else:
        from transport import verify
    verify(path, spec, 1)
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read(task + "/fit.json"))
        if meta["identity"]["kind"] not in ("r3_graph", "r3_vision"):
            raise ValueError("Unexpected candidate")
        return {k: meta[k] for k in ("errors", "seconds")}


def saved(root, plan):
    results = {}
    for task in plan["jobs"]:
        path = root / (task + ".zip")
        if path.exists():
            if digest(path) != path.with_suffix(".sha256").read_text().strip():
                raise ValueError("Archive checksum mismatch")
            results[task] = check(path, task, plan["experiment"])
    return results


def cell_source(job, tasks, restore, prior):
    source = f"tasks={tasks!r}\nrestore={restore!r}\nprior={prior!r}\n" + (
        job / "queue.py"
    ).read_text(encoding="utf8")
    compile(source, "dispatch.py", "exec")
    return source


def run():
    import threading
    import time

    sys.path.insert(0, "/job")
    from resume import send_parts, sync, recovery_point, atomic_json
    from colab_cli.cli import app
    from colab_cli.commands import files, execution, session
    from colab_cli.common import state

    root, job = Path("/returned"), Path("/job")
    plan = json.loads((job / "plan.json").read_bytes())
    if any(digest(job / n) != h for n, h in plan["hashes"].items()):
        raise ValueError("Staged inputs changed")
    name = "atlus-v2-r3-" + plan.get("runtime", digest(job / "plan.json")[:12])
    spec = plan["experiment"]
    prior = saved(root, plan)
    tasks = [task for task in plan["jobs"] if task not in prior]
    if (root / "complete.json").exists():
        return
    print("R3 remaining", len(tasks), name, flush=True)
    lock = threading.Lock()

    def client():
        with lock:
            return files.ContentsClient(state.get_session(name))

    def upload(path, remote):
        for i in range(10):
            try:
                client().upload(str(path), remote)
                return
            except Exception as exc:
                print("Retry upload", remote, type(exc).__name__, flush=True)
                if i == 9:
                    raise
                time.sleep(min(90, 5 * 2**i))

    def fetch(remote, path):
        client().download(remote, str(path))

    def read():
        tmp = root / "remote.tmp"
        try:
            fetch("progress.json", tmp)
        except FileNotFoundError:
            return None
        return json.loads(tmp.read_bytes())

    app(args=["sessions"], standalone_mode=False)
    if state.get_session(name, ignore_missing_session=True) is None:
        if not tasks:
            atomic_json(root / "complete.json", dict(experiment=spec, phase="complete"))
            return
        if app(args=["new", "--gpu", "T4", "--session", name], standalone_mode=False):
            raise RuntimeError("Allocation failed")
        status = None
    else:
        status = read()
    if not status:
        send_parts(job, plan["parts"], upload)
        restore = {}
        for task in tasks:
            point = recovery_point(root, task, spec)
            if point:
                upload(point[0], task + ".bin")
                restore[task] = point[1]["sha256"]
        dispatch = root / "dispatch.py"
        dispatch.write_text(cell_source(job, tasks, restore, prior), encoding="utf8")

        def execute():
            try:
                execution.exec_command(session=name, file=str(dispatch), timeout=32400)
            except BaseException as exc:
                print("Colab cell connection ended", type(exc).__name__, flush=True)

        thread = threading.Thread(target=execute, daemon=True)
        thread.start()
        print("Submitted autonomous queue", flush=True)
    else:
        print("Reconnected to existing session", flush=True)
    errors = 0
    last = None
    changed = time.monotonic()
    while True:
        try:
            status = read()
            if status:
                sync(root, plan, status, fetch, check)
            errors = 0
        except (ValueError, KeyError):
            raise
        except Exception as exc:
            errors += 1
            print("Retry sync", errors, type(exc).__name__, flush=True)
            time.sleep(min(90, 10 * errors))
            if errors % 5 == 0:
                app(args=["sessions"], standalone_mode=False)
                if state.get_session(name, ignore_missing_session=True) is None:
                    raise RuntimeError("Session expired. Restore on next launch.")
            continue
        if status and status != last:
            last = status
            changed = time.monotonic()
            print(status.get("phase"), status.get("current"), status.get("epoch"), flush=True)
        if status and (status["finished"] or status["phase"] == "failed"):
            verified = saved(root, plan)
            if status["phase"] == "complete" and set(verified) | set(status["skipped"]) != set(
                plan["jobs"]
            ):
                raise ValueError("Outstanding jobs")
            session.stop(session=name)
            atomic_json(
                root / ("complete.json" if status["phase"] == "complete" else "hold.json"), status
            )
            print("Released GPU", status["phase"], len(verified), "fits saved", flush=True)
            return
        if time.monotonic() - changed > 1200:
            raise RuntimeError("No progress for 20 minutes, inspect before continuing")
        time.sleep(20)


if __name__ == "__main__":
    if __package__:
        stage()
    else:
        run()
