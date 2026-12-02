"""Run metadata and a local entry point using the same workflow as Colab."""

import argparse
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from .data import build_manifest, file_hash, write_json


def start_run(output_root, settings, repo_dir, resume_run=None):
    repo = Path(repo_dir).resolve()
    source = {p.relative_to(repo).as_posix(): file_hash(p)
              for folder in [repo / "src/atlus", repo / "configs"]
              for p in sorted(folder.iterdir()) if p.suffix in {".py", ".csv"}}
    config = dict(settings=settings, source_hashes=source)
    if resume_run:
        out = Path(resume_run)
        saved = json.loads((out / "run.json").read_text())
        if saved["config"] != config:
            raise ValueError("Resume settings or source code changed. Start a new run directory.")
        return out
    out = Path(output_root) / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"
    versions = {}
    for name in ["numpy", "pandas", "Pillow", "torch", "torchvision", "scikit-learn", "matplotlib", "joblib"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    write_json(out / "run.json", dict(config=config, python=platform.python_version(), packages=versions,
                                     source_git_commit=git("rev-parse", "HEAD"), source_dirty=bool(git("status", "--porcelain"))))
    (out / "package_versions.txt").write_text("\n".join(f"{name}=={version}" for name, version in versions.items()) + "\n")
    return out


def seed_runtime(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--resume-run", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    settings = dict(random_seed=args.seed, image_size=args.image_size, batch_size=args.batch_size,
                    test_fraction=args.test_fraction, cv_folds=args.cv_folds)
    out = start_run(args.output_root, settings, repo, args.resume_run)
    manifest, audit = build_manifest(args.dataset_root, repo / "configs", out)
    print(f"Validated {len(manifest)} cities. Outputs: {out}")
    from .splits import create_or_load_splits, partition_counts
    assignments = create_or_load_splits(manifest, out, args.seed, args.test_fraction, args.cv_folds)
    print(partition_counts(manifest, assignments))
    if args.audit_only:
        return
    from .evaluation import development_plots
    from .features import extract_features
    from .preprocessing import preprocessing_config
    from .training import evaluate_final, fit_models, mean_baseline_cv
    seed_runtime(args.seed)
    development_plots(manifest, assignments, args.dataset_root, out, preprocessing_config(args.image_size))
    mean_baseline_cv(manifest, assignments, out)
    features = extract_features(manifest, args.dataset_root, out, args.image_size, args.batch_size)
    fit_models(manifest, assignments, features, out)
    print(json.dumps(evaluate_final(manifest, assignments, features, out), indent=2))


if __name__ == "__main__":
    main()
