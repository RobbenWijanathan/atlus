"""Ship a frozen development-only training fold for a timing experiment."""

from pathlib import Path
import hashlib
import json
import zipfile
from .ann_v2_bundle import sha, open_bundle

DATA = Path("dataset/outputs/simulation/catalog/ann_inbound_v2")
DEST = Path("dataset/outputs/colab-v2/epoch_01")
PROGRAM = (
    "ann_v2_models",
    "ann_v2_raster",
    "ann_v2_bundle",
    "ann_v2_fast",
    "ann_v2_train",
    "ann_v2_compare",
)
REMOTE = """from pathlib import Path
import hashlib,sys,zipfile
root=Path('/content')
parts=PARTS
folder=next(p for p in (root,Path.cwd(),Path('/')) if (p/parts[0]).is_file())
b=b''.join((folder/name).read_bytes() for name in parts)
if hashlib.sha256(b).hexdigest()!='DIGEST':
    raise ValueError('Remote checksum mismatch')
import io
with zipfile.ZipFile(io.BytesIO(b)) as z:
    z.extractall(root/'bench')
del b
sys.path.insert(0,str(root/'bench'))
from v2.ann_v2_compare import run
run(root/'bench/data')
"""


def stage():
    rows = open_bundle(DATA, smoke=True)
    meta = json.loads((DATA / "manifest.json").read_bytes())
    original = sha(DATA / "manifest.json")
    meta.update(
        source_manifest=original,
        excluded=sum(r["fold"] == 1 for r in rows),
        complete=False,
        rows=[r for r in rows if r["fold"] != 1],
    )
    if not meta["excluded"] or not meta["rows"]:
        raise ValueError("Need separate training and assessment groups")
    DEST.mkdir(exist_ok=True, parents=True)
    out = DEST / "transfer"
    out.mkdir(exist_ok=True)
    data = DEST / "epoch.zip"
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("data/manifest.json", json.dumps(meta, sort_keys=True))
        for r in meta["rows"]:
            for key in ("x", "y"):
                item = DATA / r["city"] / (key + ".npz")
                if sha(item) != r[key]:
                    raise ValueError("Changed file")
                z.write(item, "data/" + r["city"] + "/" + item.name)
        for module in PROGRAM:
            z.write(Path(__file__).with_name(module + ".py"), "v2/" + module + ".py")
        z.writestr("v2/__init__.py", "")
    parts = []
    with data.open("rb") as f:
        while chunk := f.read(6 * 1024**2):
            name = f"v2epoch{len(parts):03d}.bin"
            (out / name).write_bytes(chunk)
            parts.append(name)
    code = REMOTE.replace("PARTS", repr(parts)).replace("DIGEST", sha(data))
    compile(code, "remote.py", "exec")
    (out / "remote.py").write_text(code, encoding="utf8")
    (out / "parts.json").write_text(json.dumps(parts))
    (out / "launch.py").write_bytes(Path(__file__).with_name("ann_v2_epoch_cli.py").read_bytes())
    (DEST / "cohort.json").write_text(json.dumps(meta, indent=2))
    print(original, sha(data), len(parts), len(meta["rows"]), meta["excluded"])


if __name__ == "__main__":
    stage()
