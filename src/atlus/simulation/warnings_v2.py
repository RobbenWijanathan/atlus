"""Recover suppressed netconvert messages only if the network body is identical."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from atlus.data import file_hash, write_json
from .acquire_v2 import OUT, panel
from .experiment import run
from .net_v2 import install_programs


def body(path):
    raw = path.read_bytes()
    return raw[raw.index(b"<net ") :]


def log_path(folder):
    return folder.parent.parent / "diagnostics" / "warnings" / folder.parent.name / folder.name


def full_log(folder):
    target = log_path(folder)
    log = target / "netconvert.log"
    info = json.loads((target / "check.json").read_bytes())
    if info["log"] != file_hash(log) or info["network"] != file_hash(folder / "base.net.xml"):
        raise ValueError("Warning extraction mismatch")
    return log


def extract(folder):
    target = log_path(folder)
    if (target / "check.json").exists():
        return full_log(folder)
    data = json.loads((folder / "conversion.json").read_bytes())
    args = data["stats"]["command"][1:]
    with TemporaryDirectory(dir=folder.parent.parent) as directory:
        work = Path(directory)
        for key in ("nodes.xml", "edges.xml", "connections.xml"):
            shutil.copyfile(folder / key, work / key)
        perf = run(work, "netconvert", args + ["--aggregate-warnings", "1000000"], timeout=600)
        path = work / "base.net.xml"
        if b"<tlLogic " in path.read_bytes():
            install_programs(path, int(args[args.index("--tls.cycle.time") + 1]))
        if body(path) != body(folder / "base.net.xml"):
            raise ValueError("Network differs " + str(folder))
        log = work / "netconvert.log"
        if "total messages of type" in log.read_text(encoding="utf8"):
            raise ValueError("Warnings still suppressed")
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(log, target / log.name)
        write_json(
            target / "check.json", dict(log=file_hash(log), network=data["sha256"], stats=perf)
        )
    return full_log(folder)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    paths = sorted({args.output / c["city_id"] / ("network-" + c["policy"]) for c in panel()})
    with ProcessPoolExecutor(5) as pool:
        print(len(list(pool.map(extract, paths))), "matched warning logs")
