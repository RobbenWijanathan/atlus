"""Build the train-only Colab archive, with an independent recovery check."""

from pathlib import Path
import json
import zipfile
from .r4b_data import Panel, ROOT, digest


def build():
    Panel()
    manifest = json.loads((ROOT / "manifest.json").read_text())
    dest = ROOT / "r4b-colab.zip"
    with zipfile.ZipFile(dest.with_suffix(".tmp"), "w", allowZip64=True) as z:
        z.writestr("r4b/__init__.py", "")
        for name in ("data", "models", "train", "evaluate", "smoke"):
            path = Path(__file__).with_name("r4b_" + name + ".py")
            z.write(path, "r4b/" + path.name)
        for name in [*manifest["files"], "manifest.json"]:
            z.write(ROOT / name, "panel/" + name)
        for fold in range(1, 4):
            for name in ("predictions.npz", "history.json"):
                z.write(ROOT / f"T{fold}" / name, f"panel/T{fold}/" + name)
    with zipfile.ZipFile(dest.with_suffix(".tmp")) as z:
        if z.testzip() or any("validation" in n for n in z.namelist()):
            raise ValueError("Invalid archive")
    dest.with_suffix(".tmp").replace(dest)
    sha = digest(dest)
    print(dest, dest.stat().st_size, sha)
    cells = [
        """from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import hashlib, zipfile, subprocess, sys, torch
assert torch.cuda.is_available()
store = Path('/content/drive/MyDrive/atlus-r4b')
archive = store/'r4b-colab.zip'
with archive.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest() == 'DIGEST'
work = Path('/content/r4b-dev')
with zipfile.ZipFile(archive) as z:
    z.extractall(work)
def run(module,*args):
    subprocess.run([sys.executable,'-m','r4b.r4b_'+module,'panel',*args],cwd=work,check=True)
run('smoke','--device','cuda')""".replace("DIGEST", sha),
        """run('train',str(store/'screen'))
subprocess.run([sys.executable,'-m','r4b.r4b_evaluate','--root','panel',
                '--output',str(store/'screen')],cwd=work,check=True)""",
    ]
    notebook = dict(
        nbformat=4,
        nbformat_minor=4,
        metadata=dict(accelerator="GPU", kernelspec=dict(display_name="Python 3", name="python3")),
        cells=[
            dict(
                cell_type="code",
                execution_count=None,
                metadata={},
                outputs=[],
                source=text.splitlines(keepends=True),
            )
            for text in cells
        ],
    )
    (ROOT / "r4b-colab.ipynb").write_text(json.dumps(notebook, indent=2))


if __name__ == "__main__":
    build()
