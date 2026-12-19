"""Stage immutable Colab jobs from the same C1 panel and code as local GPU fits."""

import argparse
from pathlib import Path
import json
import zipfile
import hashlib
import shutil
from .c1_sources import save
from .c1_graphs import ROOT
from .r4p5_data import sha

TOOLS = Path("tools/colab")


def stage(panel, kind, check=False, restore=None, seed=71):
    doc = json.loads((panel / "panel.json").read_bytes())
    if "protocol" in doc:
        from .c1_protocol import validate

        validate(doc)
    if not check and not doc["milestone"]:
        raise ValueError("C1 training gate not reached")
    task = f"{kind}-{seed}"
    scratch = ROOT / "ann" / ("stage-" + task + ".tmp")

    def put(z, name, path):
        z.writestr(zipfile.ZipInfo(name), path.read_bytes())

    with zipfile.ZipFile(scratch, "w") as z:
        z.writestr(zipfile.ZipInfo("c1/__init__.py"), b"")
        for name in ("c1_net.py", "c1_train.py", "r4b_models.py"):
            put(z, "c1/" + name, Path(__file__).with_name(name))
        if "source_weights" in doc:
            put(z, "c1/c1_balance.py", Path(__file__).with_name("c1_balance.py"))
        if "anchor" in doc:
            put(z, "c1/c1_anchor.py", Path(__file__).with_name("c1_anchor.py"))
        if "protocol" in doc:
            put(z, "c1/c1_protocol.py", Path(__file__).with_name("c1_protocol.py"))
            z.writestr(zipfile.ZipInfo("seed.txt"), str(seed))
        put(z, "panel/panel.json", panel / "panel.json")
        for r in doc["records"]:
            path = panel.parents[1] / "cache" / doc["adapter"] / (r["id"] + ".npz")
            if r["split"] not in ("train", "validation") or sha(path) != r["sha"]:
                raise ValueError("Ineligible record")
            put(z, "panel/maps/" + path.name, path)
    digest = sha(scratch)
    campaign = "c1-" + digest[:12] + "-" + kind.lower() + ("-verify" if check else "")
    home = Path("dataset/outputs/colab-v2") / campaign
    dest = home / "transfer"
    out = home / "returned"
    parent = sha(restore) if restore else None
    if (home / "staging.json").exists():
        prior = json.loads((home / "staging.json").read_bytes())
        if (
            "protocol" not in doc
            or prior.get("restore") != parent
            or prior["task"] != task
            or prior["archive"] != digest
            or prior["panel"] != str(panel)
            or prior["check"] != check
            or any(sha(home / p) != v for p, v in prior["files"].items())
        ):
            raise ValueError("Incompatible existing staging " + str(home))
        scratch.unlink()
        return home
    dest.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    (out / "use-t4").touch()
    if restore:
        if sha(restore) != restore.stem.split("-")[-1] or restore.suffix != ".pt":
            raise ValueError("Restore hash")
        (out / task).mkdir(exist_ok=True)
        shutil.copyfile(restore, out / task / restore.name)
    parts = {}
    with scratch.open("rb") as source:
        while block := source.read(6 * 1024 * 1024):
            name = f"part{len(parts):05d}.bin"
            (dest / name).write_bytes(block)
            parts[name] = hashlib.sha256(block).hexdigest()
    save(dest / "parts.json", parts)
    base = (
        (TOOLS / "r4c_cell.py")
        .read_text()
        .split("def campaign():")[0]
        .replace("atlus-r4c", "atlus-" + campaign)
    )
    cell = (
        base
        + f"EXPECTED={digest!r}\nTASK={task!r}\nCHECK={check!r}\n"
        + (TOOLS / "c1_cell.py").read_text()
    )
    host = (TOOLS / "r4c_host.py").read_text()
    host = (
        host[: host.index("name='atlus-r4c")]
        + f"name='atlus-{campaign}'\ntasks={[task]!r}"
        + host[host.index("\n\ndef sha") :]
    )
    host = host.replace("time.sleep(25)", "time.sleep(8)")
    for name, code in (("cell.py", cell), ("run.py", host)):
        compile(code, name, "exec")
        (dest / name).write_text(code, encoding="utf8")
    # Isolated launcher retains existing DPAPI credentials and mounts only this job.
    launch = (TOOLS / "Atlus-Phase7.ps1").read_text()
    start = launch.index("$root = ")
    end = launch.index("if ($Action -eq 'Run'", start)
    launch = launch[:start] + "$root = $PSScriptRoot\n" + launch[end:]
    (home / "launch.ps1").write_text(launch, encoding="utf8")
    save(
        home / "staging.json",
        dict(
            archive=digest,
            task=task,
            check=check,
            panel=str(panel),
            restore=parent,
            files={
                p.relative_to(home).as_posix(): sha(p)
                for p in [*dest.iterdir(), home / "launch.ps1"]
            },
        ),
    )
    scratch.unlink()
    print(campaign, flush=True)
    return home


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", type=Path)
    cli.add_argument("kind", choices=("C", "G", "N"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--restore", type=Path)
    args = cli.parse_args()
    stage(args.panel, args.kind, args.check, args.restore)
