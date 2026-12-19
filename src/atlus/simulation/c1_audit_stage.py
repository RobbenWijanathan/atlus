"""Stage the archived routed GNN on the same primary-only folds as the C1 audit."""

from .c1_audit import OUT, read, save, sha, Path
from .p7_data import ROOT
import zipfile
import hashlib

TOOLS = Path("tools/colab")
SPEC = """    original=panel.split
    def primary(f):
        ids,stop,test=original(f)
        return ids[panel.profile[ids]],stop,test[panel.profile[test]]
    panel.split=primary
    tasks=[('B','G',f,71) for f in (1,2,3)]
"""


def stage():
    archive = ROOT / "training-b.zip"
    digest = sha(archive)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith("p7/") and not name.endswith("__init__.py"):
                assert z.read(name) == Path(__file__).with_name(Path(name).name).read_bytes()
        assert z.read("panel/index.json") == (ROOT / "panel/index.json").read_bytes()
    campaign = "c1-" + hashlib.sha256((digest + SPEC).encode()).hexdigest()[:12] + "-g"
    home = Path("dataset/outputs/colab-v2") / campaign
    if (home / "staging.json").exists():
        raise FileExistsError(home)
    dest = home / "transfer"
    dest.mkdir(exist_ok=True, parents=True)
    (home / "returned").mkdir(exist_ok=True)
    (home / "returned/use-t4").touch()
    old = Path("dataset/outputs/colab-v2/r4p7b/transfer")
    parts = read(old / "parts.json")
    import shutil

    check = hashlib.sha256()
    for name, h in parts.items():
        assert sha(old / name) == h
        check.update((old / name).read_bytes())
        shutil.copyfile(old / name, dest / name)
    assert check.hexdigest() == digest
    shutil.copyfile(old / "parts.json", dest / "parts.json")
    pre = (
        (TOOLS / "r4c_cell.py")
        .read_text()
        .split("def campaign():")[0]
        .replace("atlus-r4c", "atlus-" + campaign)
    )
    cell = (TOOLS / "p7_cell.py").read_text()
    cell = cell[: cell.index("    tasks=[")] + SPEC + cell[cell.index("    deadline=") :]
    cell = (
        pre + "EXPECTED=" + repr(digest) + "\n" + cell.replace("atlus-p7-", "atlus-audit-primary-")
    )
    host = (TOOLS / "r4c_host.py").read_text()
    tasks = ["BG1-71", "BG2-71", "BG3-71"]
    host = (
        host[: host.index("name='atlus-r4c")]
        + f"name='atlus-{campaign}'\ntasks={tasks!r}"
        + host[host.index("\n\ndef sha") :]
    )
    for name, text in [
        ("cell.py", cell),
        ("run.py", host.replace("time.sleep(25)", "time.sleep(10)")),
    ]:
        compile(text, name, "exec")
        (dest / name).write_text(text, encoding="utf8")
    launch = (TOOLS / "Atlus-Phase7.ps1").read_text()
    launch = (
        launch[: launch.index("$root = ")]
        + "$root = $PSScriptRoot\n"
        + launch[launch.index("if ($Action -eq 'Run'") :]
    )
    (home / "launch.ps1").write_text(launch, encoding="utf8")
    save(
        home / "staging.json",
        dict(
            archive=digest,
            task=tasks,
            files={
                p.relative_to(home).as_posix(): sha(p)
                for p in [*dest.iterdir(), home / "launch.ps1"]
            },
        ),
    )
    save(OUT / "legacy.json", dict(campaign=campaign, staging=sha(home / "staging.json")))
    print(campaign)


if __name__ == "__main__":
    stage()
