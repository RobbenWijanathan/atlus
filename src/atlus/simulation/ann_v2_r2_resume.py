"""R2 recovery. A single Colab cell owns the queue, the local process mirrors it."""

import hashlib
import json
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, record):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(record), encoding="utf8")
    tmp.replace(path)


def remote_queue(root, out, spec, tasks, train, restore):
    """Executed in the foreground of the same GPU kernel as setup."""
    import shutil
    import zipfile

    state = dict(experiment=spec, done={}, active=None, finished=False)

    def publish():
        atomic_json(root / "progress.json", state)

    for task in tasks:
        folder = out / task
        archive = root / (task + ".zip")
        if archive.exists() and (folder / "fit.json").exists():
            state["done"][task] = digest(archive)
            continue
        state["active"] = None
        publish()
        if task in restore:
            saved = root / (task + ".bin")
            if digest(saved) != restore[task]:
                raise ValueError("Checkpoint checksum mismatch")
            folder.mkdir(exist_ok=True)
            if not (folder / "resume.pt").exists():
                tmp = folder / "upload.partial"
                shutil.copyfile(saved, tmp)
                tmp.replace(folder / "resume.pt")

        def snapshot(path, epoch):
            # Use an immutable filename. Downloads may overlap the next save.
            dest = root / f"{task}-epoch{epoch}.bin"
            tmp = dest.with_suffix(".partial")
            shutil.copyfile(path, tmp)
            tmp.replace(dest)
            state["active"] = [task, epoch, digest(dest)]
            publish()

        train(task, snapshot)
        tmp = archive.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w") as z:
            z.write(out / "experiment.json", "experiment.json")
            for leaf in ("fit.json", "oof.npz", "resume.pt"):
                z.write(folder / leaf, task + "/" + leaf)
        tmp.replace(archive)
        state["done"][task] = digest(archive)
        state["active"] = None
        publish()
    state["finished"] = True
    publish()


def recovery_point(root, task, spec):
    meta = root / (task + ".json")
    if not meta.exists():
        return None
    info = json.loads(meta.read_bytes())
    if info["experiment"] != spec or info["task"] != task or info["epoch"] not in range(5, 101, 5):
        raise ValueError("Foreign recovery point")
    path = root / f"{task}-epoch{info['epoch']}.bin"
    if digest(path) != info["sha256"]:
        raise ValueError("Damaged recovery point")
    return path, info


def sync(root, plan, status, fetch, check_archive):
    if status["experiment"] != plan["experiment"] or not set(status["done"]) <= set(plan["jobs"]):
        raise ValueError("Foreign Colab progress")
    for task, expected in status["done"].items():
        path = root / (task + ".zip")
        if path.exists():
            continue
        tmp = path.with_suffix(".zip.partial")
        fetch(path.name, tmp)
        if digest(tmp) != expected:
            raise ValueError("Incomplete archive")
        check_archive(tmp, task, plan["experiment"])
        path.with_suffix(".sha256").write_text(expected)
        tmp.replace(path)
        print("Verified", task, flush=True)
    if status["active"]:
        task, epoch, expected = status["active"]
        if task not in plan["jobs"] or epoch not in range(5, 101, 5):
            raise ValueError("Invalid progress")
        prior = recovery_point(root, task, plan["experiment"])
        if (root / (task + ".zip")).exists() or (prior and prior[1]["epoch"] >= epoch):
            return
        path = root / f"{task}-epoch{epoch}.bin"
        tmp = path.with_suffix(".partial")
        fetch(path.name, tmp)
        if digest(tmp) != expected:
            raise ValueError("Incomplete checkpoint")
        tmp.replace(path)
        atomic_json(
            root / (task + ".json"),
            dict(experiment=plan["experiment"], task=task, epoch=epoch, sha256=expected),
        )
        print("Saved", task, epoch, flush=True)
    atomic_json(root / "progress.json", status)


def send_parts(job, parts, upload):
    def send(part):
        upload(job / part, part)

    with ThreadPoolExecutor(max_workers=4) as workers:
        for i, _ in enumerate(workers.map(send, parts), 1):
            if i % 5 == 0 or i == len(parts):
                print("Uploaded", i, "of", len(parts), flush=True)


def dispatch(job, root, plan, queue, check_archive, remaining):
    from colab_cli.cli import app
    from colab_cli.commands import files, execution, session
    from colab_cli.common import state

    name = "atlus-v2-r2-" + digest(job / "plan.json")[:12]
    spec = plan["experiment"]
    sessions = threading.Lock()
    aborted = threading.Event()

    def upload(path, remote):
        for attempt in range(10):
            if aborted.is_set():
                raise RuntimeError("Transfer cancelled after upload failure")
            try:
                with sessions:
                    client = files.ContentsClient(state.get_session(name))
                client.upload(str(path), remote)
                return
            except Exception as exc:
                print("Upload interrupted", type(exc).__name__, flush=True)
                if attempt == 9 or (attempt >= 2 and isinstance(exc, FileNotFoundError)):
                    aborted.set()
                    raise RuntimeError("Upload failed") from None
                aborted.wait(min(120, 5 * 2**attempt))

    def fetch(remote, target):
        files.ContentsClient(state.get_session(name)).download(remote, str(target))

    def read():
        path = root / "remote.tmp"
        try:
            fetch("progress.json", path)
        except FileNotFoundError:
            return None
        return json.loads(path.read_bytes())

    app(args=["sessions"], standalone_mode=False)
    existing = state.get_session(name, ignore_missing_session=True)
    if existing is None:
        if app(args=["new", "--gpu", "T4", "--session", name], standalone_mode=False):
            raise RuntimeError("Allocation failed")
        status = None
    else:
        status = read()
    if status:
        print("Reattached to Colab queue", flush=True)
        sync(root, plan, status, fetch, check_archive)
    thread = None
    failures = []
    if not status:
        send_parts(job, plan["parts"], upload)
        saved = {}
        for task in queue:
            prior = recovery_point(root, task, spec)
            if prior:
                upload(prior[0], task + ".bin")
                saved[task] = prior[1]["sha256"]
        script = root / "dispatch.py"
        script.write_text(
            "tasks="
            + repr(queue)
            + "\nrestore="
            + repr(saved)
            + "\n"
            + (job / "queue.py").read_text(encoding="utf8"),
            encoding="utf8",
        )

        def execute():
            try:
                execution.exec_command(session=name, file=str(script), timeout=7200)
            except BaseException as exc:
                failures.append(type(exc).__name__)

        thread = threading.Thread(target=execute, daemon=True)
        thread.start()
    last_change = time.monotonic()
    last = None
    errors = 0
    while True:
        time.sleep(25)
        try:
            status = read()
            if status:
                sync(root, plan, status, fetch, check_archive)
            errors = 0
        except (ValueError, KeyError):
            raise
        except Exception as exc:
            errors += 1
            print("Sync interrupted", type(exc).__name__, errors, flush=True)
            if errors % 5 == 0:
                try:
                    app(args=["sessions"], standalone_mode=False)
                except (Exception, SystemExit):
                    continue
                if state.get_session(name, ignore_missing_session=True) is None:
                    raise RuntimeError("Runtime expired. Relaunch from durable checkpoints.")
            continue
        if status != last:
            last_change = time.monotonic()
            last = status
        if status and status["finished"]:
            if remaining(root, plan):
                raise RuntimeError("Missing returned fits")
            if thread:
                thread.join(20)
            session.stop(session=name)
            print("All fits saved and verified", flush=True)
            return
        if failures and not status and time.monotonic() - last_change > 180:
            raise RuntimeError("No active queue after setup failure " + failures[0])
        if time.monotonic() - last_change > 1200:
            raise RuntimeError("Queue stalled. Check the remote runtime before resuming.")
