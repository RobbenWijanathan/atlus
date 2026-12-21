"""Locate the research workspace in either a checkout or a standalone copy."""
from pathlib import Path

parent = Path(__file__).resolve().parent.parent
ROOT = parent if (parent / "atlus-surrogate").is_dir() else parent.parent
