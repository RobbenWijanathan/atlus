"""Stage the verified R1 notebook for one headless Colab session, using the project CLI."""

import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile
from tempfile import TemporaryDirectory
from uuid import uuid4


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(dest):
    from .ann_v2_colab import notebook, program
    from .ann_v2_models import PRIMARY_NETS

    archive = dest / "inbound-v2.zip"
    checksum = digest(archive)
    if checksum != (dest / "inbound-v2.zip.sha256").read_text().split()[0]:
        raise ValueError("Damaged archive")
    with zipfile.ZipFile(archive) as z:
        if any(z.read(path) != body for path, body in program().items()):
            raise ValueError("Restage updated trainer")
    job = dest / "transfer"
    job.mkdir(exist_ok=True)
    (dest / "returned").mkdir(exist_ok=True)
    shutil.copyfile(__file__, job / "run.py")
    parts = []
    with archive.open("rb") as f:
        while piece := f.read(6 * 1024**2):
            name = f"r1part{len(parts):03d}.bin"
            (job / name).write_bytes(piece)
            parts.append(name)
    (job / "parts.json").write_text(json.dumps(parts))
    # Reuse notebook source and archive checks for the remote session.
    setup = "".join(notebook()["cells"][1]["source"])
    prefix = f"""from pathlib import Path
import os,shutil
parts={parts!r}
root=next(p for p in (Path('/content'),Path.cwd(),Path('/')) if (p/parts[0]).is_file())
os.environ['ATLUS_ROOT']='/content/atlus-r1'
base=Path(os.environ['ATLUS_ROOT'])
base.mkdir(exist_ok=True)
with (base/'inbound-v2.zip').open('wb') as stream:
    for name in parts:
        with (root/name).open('rb') as source:
            shutil.copyfileobj(source,stream)
(base/'inbound-v2.zip.sha256').write_text({checksum!r})
"""

    def write(name, source):
        compile(source, name, "exec")
        (job / name).write_text(source, encoding="utf8")

    write(
        "setup.py",
        prefix
        + setup
        + """
from v2.ann_v2_train import experiment
import json
torch.backends.cudnn.allow_tf32=False
qualify(data,out)
assert json.loads((out/'qualification.json').read_bytes())['passed']
shutil.copyfile(out/'qualification.json',root/'r1-qualified.json')
""",
    )
    tasks = [
        ("references", list(("mean", "directness", "ridge", "trees")), list(range(1, 6)), [71], 20)
    ]
    # Retain earlier three-seed archives under their original identities. A
    # disconnect on future work should cost at most the current seed.
    existing = {p.stem for p in (dest / "returned").rglob("*.zip")}
    for kind in PRIMARY_NETS:
        for fold in range(1, 6):
            group = f"{kind}-{fold}"
            if group in existing:
                if any(name.startswith(group + "-s") for name in existing):
                    raise ValueError("Overlapping seed and fold archives: " + group)
                tasks.append((group, [kind], [fold], [71, 72, 73], 3))
            else:
                for seed in (71, 72, 73):
                    tasks.append((f"{group}-s{seed}", [kind], [fold], [seed], 1))
    jobs = []
    for name, kinds, folds, seeds, count in tasks:
        write(
            name + ".py",
            f"""from v2.ann_v2_models import BASELINES
expected=experiment(data,False,100,.001)
qualification=json.loads((out/'qualification.json').read_bytes())
if not qualification['passed'] or qualification['experiment']!=expected:
    raise ValueError('Missing or incompatible qualification')
execute(data,out,{kinds!r},{folds!r},{seeds!r})
rd=out/'development'
archive=root/'{name}.zip'
with zipfile.ZipFile(archive,'w') as z:
    z.write(rd/'experiment.json','experiment.json')
    for kind in {kinds!r}:
        for fold in {folds!r}:
            for seed in ([0] if kind in BASELINES else {seeds!r}):
                fit=rd/f'{{kind}}-f{{fold}}-s{{seed}}'
                for file in sorted(fit.iterdir()):
                    if file.is_file():
                        z.write(file,str(file.relative_to(rd)))
(root/'{name}.sha256').write_text(digest(archive))
""",
        )
        jobs.append([name, count])
    (job / "jobs.json").write_text(json.dumps(jobs))
    write(
        "evaluate.py",
        """evaluate(data,out,PRIMARY)
shutil.copyfile(out/'development'/'evaluation.json',root/'r1-evaluation.json')
""",
    )
    print(len(parts), "transfer parts,", sum(count for name, count in jobs), "fits")


def verify(path, expected, count):
    with zipfile.ZipFile(path) as z:
        if json.loads(z.read("experiment.json")) != expected:
            raise ValueError("Foreign result")
        fits = [p for p in z.namelist() if p.endswith("/fit.json")]
        if len(set(fits)) != count or len(fits) != count or z.testzip() is not None:
            raise ValueError("Incomplete result")
        for name in fits:
            folder = name.split("/")[0]
            meta = json.loads(z.read(name))
            ident = meta["identity"]
            if ident != dict(expected, kind=ident["kind"], fold=ident["fold"], seed=ident["seed"]):
                raise ValueError("Different experiment")
            if folder != f"{ident['kind']}-f{ident['fold']}-s{ident['seed']}":
                raise ValueError("Fold mismatch")
            for key, artifact in [("predictions", "oof.npz"), ("checkpoint", "resume.pt")]:
                if key == "checkpoint" and ident["seed"] == 0:
                    continue
                if hashlib.sha256(z.read(folder + "/" + artifact)).hexdigest() != meta[key]:
                    raise ValueError("Changed fold data")


def fit_names(task, spec):
    if task == "references":
        return {
            f"{kind}-f{fold}-s0"
            for kind in spec["candidates"][:4]
            for fold in range(1, spec["splits"] + 1)
        }
    group, sep, value = task.partition("-s")
    kind, fold = group.split("-")
    if kind not in spec["candidates"][4:] or int(fold) not in range(1, spec["splits"] + 1):
        raise ValueError("Unknown training group")
    if sep:
        if value not in map(str, spec["seeds"]):
            raise ValueError("Unknown seed")
        return {f"{kind}-f{fold}-s{value}"}
    return {f"{kind}-f{fold}-s{seed}" for seed in spec["seeds"]}


def recovery(returned, jobs, bundle):
    """Reuse only complete, verified groups. Keep earlier attempts immutable."""
    sources = [returned, *sorted(returned.glob("continued-*"))]
    done = set()
    expected = None
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as restore:
        for source in sources:
            report = source / "r1-qualified.json"
            if not report.is_file():
                if any(source.glob("*.zip")):
                    raise ValueError("Cannot verify results without qualification")
                continue
            q = json.loads(report.read_bytes())
            if not q["passed"] or (expected is not None and q["experiment"] != expected):
                raise ValueError("Mixed or failed qualification")
            if expected is None:
                expected = q["experiment"]
                restore.writestr("experiment.json", json.dumps(expected))
            for task, count in jobs:
                path = source / (task + ".zip")
                if not path.exists():
                    continue
                if (
                    task in done
                    or digest(path) != (source / (task + ".sha256")).read_text().strip()
                ):
                    raise ValueError("Duplicate group or checksum mismatch: " + task)
                verify(path, expected, count)
                names = fit_names(task, expected)
                with zipfile.ZipFile(path) as z:
                    if {p for p in z.namelist() if p.endswith("/fit.json")} != {
                        n + "/fit.json" for n in names
                    }:
                        raise ValueError("Unexpected folds or seeds for " + task)
                    for folder in sorted(names):
                        for leaf in ("fit.json", "oof.npz"):
                            file = folder + "/" + leaf
                            restore.writestr(file, z.read(file))
                done.add(task)
    return done, expected


def restore_script(checksum):
    return f"""prior=root/'prior.bin'
if digest(prior)!={checksum!r}:
    raise ValueError('Resume transfer mismatch')
with zipfile.ZipFile(prior) as z:
    if json.loads(z.read('experiment.json'))!=experiment(data,False,100,.001):
        raise ValueError('Incompatible prior results')
    z.extractall(out/'development')
print('Restored prior held-out predictions')
"""


def retry_connection(call, *args, **kwargs):
    """Retry only broken transports. No new session, seed or experiment."""
    for attempt in range(4):
        try:
            return call(*args, **kwargs)
        except Exception as exc:
            cause = exc.__context__ if type(exc).__name__ == "Exit" else exc
            transient = (
                isinstance(cause, (ConnectionError, TimeoutError))
                or (isinstance(cause, RuntimeError) and str(cause) == "Connection was lost.")
                or (
                    type(cause).__module__ in ("requests.exceptions", "google.auth.exceptions")
                    and type(cause).__name__
                    in ("ConnectionError", "ReadTimeout", "ConnectTimeout", "TransportError")
                )
            )
            if not transient or attempt == 3:
                raise
            delay = 10 * 2**attempt
            print(
                f"Connection interrupted. Reconnecting to the same session in {delay}s.", flush=True
            )
            time.sleep(delay)


def run():
    from colab_cli.cli import app
    from colab_cli.commands import files, execution, session
    from colab_cli.common import state

    job, returned = Path("/job"), Path("/returned")
    jobs = json.loads((job / "jobs.json").read_bytes())
    prior = returned
    suffix = ""
    if any(returned.iterdir()):
        suffix = "-" + uuid4().hex[:12]
        returned = prior / ("continued" + suffix)
    name = "atlus-v2-r1" + suffix

    def execute(file, timeout):
        # A second execution queues behind the first on the same kernel.
        # The trainer verifies and skips any already-published fit, otherwise
        # restoring the most recent five-epoch checkpoint.
        retry_connection(
            execution.exec_command, session=name, file=str(job / file), timeout=timeout
        )

    def get(file):
        target = returned / file
        if target.exists():
            raise FileExistsError(target)
        tmp = target.with_suffix(target.suffix + ".partial")
        retry_connection(files.download, session=name, remote_path=file, local_path=str(tmp))
        if not tmp.is_file():
            raise ValueError("Missing download " + file)
        tmp.rename(target)
        return target

    if suffix:
        returned.mkdir()
    bundle = returned / "prior.bin"
    done, previous = recovery(prior, jobs, bundle)
    if done:
        print("Reusing verified groups:", sorted(done), flush=True)
    if len(done) == len(jobs) and any(prior.rglob("r1-evaluation.json")):
        print("All results already returned. No GPU allocated.")
        return
    reconnect = False
    if done:
        app(args=["sessions"], standalone_mode=False)
        for source in [prior, *sorted(prior.glob("continued-*"))]:
            if not (source / "r1-qualified.json").exists():
                continue
            old = "atlus-v2-r1" + (source.name[len("continued") :] if source != prior else "")
            if state.get_session(old, ignore_missing_session=True) is not None:
                name = old
                reconnect = True
                print("Reconnecting to the previous qualified T4", flush=True)
                break
    if not reconnect and app(args=["new", "--gpu", "T4", "--session", name], standalone_mode=False):
        raise RuntimeError("Allocation failed")
    try:
        if not reconnect:
            for file in json.loads((job / "parts.json").read_bytes()):
                retry_connection(
                    files.upload, session=name, local_path=str(job / file), remote_path=file
                )
            execute("setup.py", 1800)
        result = json.loads(get("r1-qualified.json").read_bytes())
        if not result["passed"]:
            raise ValueError("Qualification failed")
        if done and not reconnect:
            if result["experiment"] != previous:
                raise ValueError("Experiment changed since the previous run")
            retry_connection(
                files.upload, session=name, local_path=str(bundle), remote_path="prior.bin"
            )
            with TemporaryDirectory() as tmp:
                code = Path(tmp) / "restore.py"
                code.write_text(restore_script(digest(bundle)), encoding="utf8")
                execute(code, 180)
        if reconnect and result["experiment"] != previous:
            raise ValueError("Different remote session")
        for task, count in jobs:
            if task in done:
                continue
            execute(task + ".py", 7200)
            checksum = get(task + ".sha256").read_text().strip()
            archive = get(task + ".zip")
            if checksum != digest(archive):
                raise ValueError("Transfer mismatch")
            verify(archive, result["experiment"], count)
            print("Verified", task, flush=True)
        execute("evaluate.py", 600)
        get("r1-evaluation.json")
    finally:
        session.stop(session=name)


if __name__ == "__main__":
    if __package__:
        stage(Path("dataset/outputs/colab-v2/r1"))
    else:
        run()
