"""Build a self-contained Colab notebook pinned to the audited development file."""

import hashlib
import json
from pathlib import Path
from atlus.data import file_hash
from .ann_export import BUNDLE

NOTEBOOK = Path("notebook/04_sumo_inbound.ipynb")


def notebook(checksum):
    cells = []

    def add(kind, body):
        source = body.strip() + "\n"
        cell = dict(
            cell_type=kind,
            id=hashlib.sha256(source.encode()).hexdigest()[:10],
            metadata={},
            source=source.splitlines(keepends=True),
        )
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        "markdown",
        """
# Atlus · Inbound road-network scoring
Use a GPU runtime in Colab. Run all cells and select **atlus_inbound_v1.npz** when prompted.
The notebook uses the runtime's PyTorch, NumPy and scikit-learn. No checkout, SUMO installation,
Drive mount or raw road files are needed. The upload contains map identifiers, derived features,
group membership and simulation results. Identifiers are used for auditing and grouping only.

This is a feasibility experiment. It estimates service at 1,000 and 4,000 inbound requests
and the chance that at least 10% of requests are running or waiting at the horizon.
The 24 pilots always train. Each of the 51 development maps gets one prediction per model
from a fold that excludes its whole metro group. Calibration and confirmation remain sealed.
The benchmark uses uniform road capacity and its original turn rules. It does not estimate
observed city congestion.
""",
    )
    add(
        "code",
        f"""
from pathlib import Path
import hashlib
import sys
import shutil

EXPECTED = "{checksum}"
# For persistent storage, set ROOT to an existing mounted folder before running this cell.
ROOT = Path.cwd()
DATA = ROOT / "{BUNDLE.name}"
SMOKE = False  # True runs one epoch with one seed. Keep those results separate.
IN_COLAB = 'google.colab' in sys.modules
if not DATA.is_file() and IN_COLAB:
    from google.colab import files
    upload = files.upload()
    if len(upload)!=1 or hashlib.sha256(next(iter(upload.values()))).hexdigest()!=EXPECTED:
        raise ValueError('Select the matching file for notebook 04')
    DATA.write_bytes(next(iter(upload.values())))
    del upload
if not DATA.is_file() or hashlib.sha256(DATA.read_bytes()).hexdigest()!=EXPECTED:
    raise ValueError('Place the matching bundle in ROOT')
print('Verified', DATA.name)
""",
    )
    add(
        "markdown",
        """
### Models and fixed settings
The mean, directness ridge, summary ridge and boosted trees establish simple comparisons.
A1 uses a dense neural network. A2 adds separate permutation-invariant road and turn encoders.
I0 uses map geometry and access flags. I1 adds static directness and route availability.
Only training data determines scaling. Every metro has equal total weight.
The two load-specific score outputs use squared error on a 0–1 scale.
The two risk outputs use squared error against event rates with weight 0.1.
Run-level Brier scores are calculated separately for evaluation.

The default compares three optimization seeds at 100 fixed epochs with no tuning or early stopping.
Use separate inner grouped validation before any hyperparameter search.
Completed folds resume from the same results directory. Preserve that directory outside a temporary
runtime to resume after a reset. The final cell downloads results including CPU-readable checkpoints.
""",
    )
    trainer = Path(__file__).with_name("ann_train.py").read_text(encoding="utf8")
    add("code", trainer)
    add(
        "code",
        f"""
print('PyTorch', torch.__version__, torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')
OUT = ROOT / ('inbound_{checksum[:8]}_{hashlib.sha256(trainer.encode()).hexdigest()[:8]}_' + ('smoke' if SMOKE else 'development'))
metrics = experiment(DATA, EXPECTED, OUT, epochs=1 if SMOKE else 100,
                     seeds=(71,) if SMOKE else (71,72,73))
""",
    )
    add(
        "markdown",
        """
### Development diagnostics
Read the 4,000-request root mean square error (RMSE) in score points as the primary diagnostic.
Lower is better. Check both loads, individual seeds, signed error, worst-decile error and risk in
**metrics.csv**. Seed averages below are ensembles. **oof.csv** contains map-level predictions.
Sparse risk bins are descriptive. These folds cannot establish final generalization or choose a winner.
""",
    )
    add(
        "code",
        """
if SMOKE:
    print('Execution check only. Ignore accuracy.')
else:
    for r in metrics:
        if r['load']==4000 and '_seed' not in r['model']:
            print(f"{r['model']:18s} RMSE {r['rmse']:6.2f}   Brier {r['brier']:.4f}")
archive = shutil.make_archive(str(OUT),'zip',OUT)
print(archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
""",
    )
    return dict(
        cells=cells,
        metadata=dict(
            accelerator="GPU",
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        ),
        nbformat=4,
        nbformat_minor=5,
    )


if __name__ == "__main__":
    NOTEBOOK.write_text(
        json.dumps(notebook(file_hash(BUNDLE)), indent=1, ensure_ascii=False) + "\n",
        encoding="utf8",
    )
