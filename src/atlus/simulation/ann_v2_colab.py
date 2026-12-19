"""Generate notebook 05 or stage a verified shareable archive for a headless GPU."""

import argparse
import hashlib
from pathlib import Path
import zipfile

from .ann_v2_bundle import open_bundle, sha, dump

from .ann_v2_train import PROGRAM as TRAINING

PROGRAM = TRAINING + ("ann_v2_compare", "ann_v2_qualify")
NOTEBOOK = Path("notebook/05_road_network_v2.ipynb")


def program():
    return {f"v2/{k}.py": Path(__file__).with_name(k + ".py").read_bytes() for k in PROGRAM}


def stage(data, dest, smoke=False):
    rows = open_bundle(data, smoke=smoke)
    dest.mkdir(parents=True, exist_ok=True)
    filename = "integration.zip" if smoke else "inbound-v2.zip"
    archive = dest / filename
    tmp = dest / (filename + ".partial")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        z.write(data / "manifest.json", "data/manifest.json")
        for row in rows:
            for k in ("x.npz", "y.npz"):
                f = data / row["city"] / k
                z.write(f, "data/" + row["city"] + "/" + k)
        for path, body in program().items():
            z.writestr(path, body)
        z.writestr("v2/__init__.py", b"")
    tmp.replace(archive)
    checksum = sha(archive)
    (dest / (filename + ".sha256")).write_text(checksum + "  " + filename + "\n", encoding="utf8")
    print(archive, checksum)
    return archive


def notebook():
    cells = []

    def add(kind, source):
        source = source.strip() + "\n"
        cell = dict(
            id=hashlib.sha256(source.encode()).hexdigest()[:12],
            cell_type=kind,
            metadata={},
            source=source.splitlines(keepends=True),
        )
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        "markdown",
        """
# Road network scoring · V2 development
Use a fresh GPU runtime with the verified inbound-v2.zip and its .sha256 sidecar in
/content. The archive contains static features for development maps, separate simulator
targets and the same training code as the local runner. No Drive mount is required.
The default profiles full graphs on one training fold. Set ATLUS_MODE to qualify
to check numerical agreement and restart before the first fit. Run training in
shards, keeping the results directory between jobs. Use the final evaluation cell
only after all folds, seeds and baselines have been collected.
""",
    )
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in program().items()}
    add(
        "code",
        f"""
import hashlib, sys, zipfile, os, torch
from pathlib import Path
BASE = Path(os.environ.get('ATLUS_ROOT','/content'))
archive = BASE/'inbound-v2.zip'
if not torch.cuda.is_available():
    raise RuntimeError('A CUDA GPU is required')
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()
if digest(archive) != (BASE/'inbound-v2.zip.sha256').read_text().split()[0]:
    raise ValueError('Transfer checksum mismatch')
work = BASE/'inbound-v2'
with zipfile.ZipFile(archive) as z:
    expected = {digests!r}
    names = z.namelist()
    if len(names)!=len(set(names)) or any(not (work / n).resolve().is_relative_to(work.resolve())
        or not n.startswith(('data/', 'v2/')) for n in names):
        raise ValueError('Unexpected archive member')
    if set(n for n in names if n.startswith('v2/'))!=set(expected)|{{'v2/__init__.py'}} or z.read('v2/__init__.py'):
        raise ValueError('Unexpected source files')
    for name,h in expected.items():
        if hashlib.sha256(z.read(name)).hexdigest()!=h:
            raise ValueError('Notebook and trainer revisions differ')
    z.extractall(work)
sys.path.insert(0,str(work))
from v2.ann_v2_train import execute, PRIMARY, PRIMARY_NETS, SEEDS
from v2.ann_v2_bundle import open_bundle
from v2.evaluate_v2 import evaluate
from v2.ann_v2_qualify import qualify
data, out = work/'data', BASE/'results-v2'
print(len(open_bundle(data)), 'maps on', torch.cuda.get_device_name())
""",
    )
    add(
        "code",
        """
# Each job keeps an independent resumable checkpoint. Change the environment
# variables before executing the cell to select a shard.
mode = os.environ.get('ATLUS_MODE','profile')
models = os.environ.get('ATLUS_MODELS',' '.join(PRIMARY_NETS if mode=='profile' else PRIMARY)).split()
folds = list(map(int,os.environ.get('ATLUS_FOLDS','1').split()))
seeds = list(map(int,os.environ.get('ATLUS_SEEDS','71').split()))
if mode=='qualify':
    qualify(data,out)
elif mode in ('train','profile'):
    execute(data,out,models,folds,seeds,profile=(mode=='profile'))
elif mode=='evaluate':
    results = evaluate(data,out,PRIMARY)
    print({k:round(v['high_rmse'],3) for k,v in results.items()})
else:
    raise ValueError(mode)
""",
    )
    add(
        "markdown",
        """
## Sharding and recovery
For example, set ATLUS_MODE to train, ATLUS_MODELS to mean directness ridge trees dense,
ATLUS_FOLDS to 1 2 3 4 5 and ATLUS_SEEDS to 71 72 73. Repeat with cnn road route.
R1 requires 20 baseline and 60 neural jobs. Preserve the whole results-v2
folder outside the temporary runtime, including resume.pt. Restore it to the same
location in the next session. Interrupted fits resume from the latest five-epoch
checkpoint. Completed fits are verified and skipped. Use evaluate for the complete
comparison. Scores are conditional on inbound demand. No confirmation data is used.
""",
    )
    add(
        "code",
        """
import shutil
saved = Path(shutil.make_archive(str(BASE/'atlus-results-v2'),'zip',root_dir=out))
saved.with_suffix('.zip.sha256').write_text(digest(saved)+'  '+saved.name+'\\n')
print(saved, digest(saved))
""",
    )
    return dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(
            accelerator="GPU",
            kernelspec=dict(display_name="Python 3", name="python3", language="python"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("dataset/outputs/colab-v2"))
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    dump(NOTEBOOK, notebook())
    if a.data:
        stage(a.data, a.dest, a.smoke)
