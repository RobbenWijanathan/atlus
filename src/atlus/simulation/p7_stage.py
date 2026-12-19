"""Freeze a new data/code release for CPU and Colab. Preserve original R4C scripts."""

import json
import zipfile
from pathlib import Path
import numpy as np
from .p7_data import ROOT, Panel, sha, schedule, encode, decode
from .r4p5_banks import d, ROSTER

TOOLS = Path("tools/colab")
BASE = Path("dataset/outputs/colab-v2/r4p7b")
DEST = BASE / "transfer"
MODS = [
    "p7_models",
    "p7_data",
    "p7_train",
    "p7_check",
    "r4p6_train",
    "r4p6_models",
    "r4p6_data",
    "r4b_models",
    "r4p5_data",
    "r4p5_models",
]


def contract(panel):
    for fold in [1, 2, 3, 0]:
        fit, stop, test = panel.split(fold)
        if not panel.mixed and panel.real[fit].any():
            raise ValueError("Unadmitted training data")
        weights = panel.weights(fit, True)
        if (weights <= 0).any() or not np.isclose(weights.sum(), 1):
            raise ValueError("Weights")
        if fold and panel.score(stop, panel.y[stop]) > 1e-8:
            raise ValueError("Stop score")
        for tier in "B":
            r = encode(panel.y, panel.b[tier])
            np.testing.assert_allclose(decode(r, panel.b[tier], panel.profile), panel.y, atol=1e-7)
        print(fold, len(fit), len(stop), len(test), flush=True)
    files = [Path(__file__).with_name(n + ".py") for n in MODS] + list(
        Path(__file__).parent.glob("p7_*.py")
    )
    files += [
        ROOT / "panel/index.json",
        Path(__file__).with_name("phase6_score.py"),
        d.REPORT / "r4_phase7_plan.md",
        d.REPORT / "r4_phase7_theory.md",
        d.REPORT / "r4_phase7_evidence.json",
        TOOLS / "p7_cell.py",
        TOOLS / "r4c_cell.py",
        TOOLS / "r4c_host.py",
        TOOLS / "Resume-Phase7.ps1",
        TOOLS / "Atlus-Colab.ps1",
    ]
    return {str(p): sha(p) for p in files}


def put(z, label, data):
    item = zipfile.ZipInfo(label)
    item.compress_type = zipfile.ZIP_STORED
    z.writestr(item, data)


def stage():
    panel = Panel()
    contract_hashes = contract(panel)
    DEST.mkdir(parents=True, exist_ok=True)
    returned = BASE / "returned"
    returned.mkdir(exist_ok=True)
    (returned / "use-t4").touch()
    d.freeze(ROOT / "lock-b.json", contract_hashes)
    dest = ROOT / "training-b.zip"
    with zipfile.ZipFile(dest.with_suffix(".tmp"), "w") as z:
        put(z, "p7/__init__.py", "")
        for name in MODS:
            src = Path(__file__).with_name(name + ".py")
            put(z, "p7/" + src.name, src.read_bytes())
        for path in [panel.root / "index.json", *sorted(set(panel.paths))]:
            put(z, "panel/" + path.relative_to(panel.root).as_posix(), path.read_bytes())
    dest.with_suffix(".tmp").replace(dest)
    digest = sha(dest)
    parts = {}
    with dest.open("rb") as f:
        while block := f.read(6 * 1024 * 1024):
            part = DEST / f"part{len(parts):03d}.bin"
            part.write_bytes(block)
            parts[part.name] = sha(part)
    d.freeze(DEST / "parts.json", parts)
    prelude = (TOOLS / "r4c_cell.py").read_text().split("def campaign():")[0]
    prelude = prelude.replace("atlus-r4c", "atlus-r4p7b")
    cell = prelude + "EXPECTED=" + repr(digest) + "\n" + (TOOLS / "p7_cell.py").read_text()
    host = (TOOLS / "r4c_host.py").read_text()
    tasks = [f"{t}{k}{f}-{s}" for t, k, f, s in schedule() if f in (2, 3)]
    host = (
        host[: host.index("name='atlus-r4c")]
        + "name='atlus-r4p7b-"
        + digest[:12]
        + "'\ntasks="
        + repr(tasks)
        + host[host.index("\n\ndef sha") :]
    )
    host = host.replace("timeout=43200", "timeout=86400")
    host = host.replace(
        "            client().download(path.parent",
        "            start=time.time()\n            client().download(path.parent",
    )
    host = host.replace(
        "            print('Verified',rel,flush=True)",
        "            print('Verified',rel,round(time.time()-start,2),flush=True)",
    )
    host = host.replace("time.sleep(25)", "time.sleep(15)")
    for name, text in [("run.py", host), ("cell.py", cell)]:
        compile(text, name, "exec")
        (DEST / name).write_text(text, encoding="utf8")
    # Separate path avoids changing the hash-pinned R4C sign-in helper.
    launcher = (TOOLS / "Atlus-Colab.ps1").read_text().replace("'r3','r4c'", "'r3','r4c','r4p7b'")
    if "'r4p7b'" not in launcher:
        raise ValueError("CLI interface changed")
    (TOOLS / "Atlus-Phase7.ps1").write_text(launcher)
    d.freeze(
        BASE / "staging.json",
        {
            p.name: sha(p)
            for p in [
                DEST / "parts.json",
                DEST / "run.py",
                DEST / "cell.py",
                TOOLS / "Atlus-Phase7.ps1",
            ]
        },
    )
    print("archive", digest, "parts", len(parts), flush=True)


if __name__ == "__main__":
    stage()
