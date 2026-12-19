"""Frozen development panel with repeated real targets. Pure reader usable on Colab."""

from pathlib import Path
import json
import numpy as np
from .r4p6_data import Panel as Base, encode, decode, sha

ROOT = Path("dataset/outputs/r4p7")
GPU = ROOT.parent / "colab-v2/r4p7b/returned"


def schedule():
    return [("B", k, f, 71) for f in (1, 2, 3) for k in "GLQ"]


class Panel(Base):
    def __init__(self, root=ROOT / "panel"):
        super().__init__(root)
        self.time = np.array([r["time"] for r in self.rows], dtype="f")
        self.pooled = np.array([r["pooled"] for r in self.rows], dtype="f")
        if self.time.shape != (1101, 7, 3) or self.pooled.shape != (1101, 196):
            raise ValueError("Input shape")
        if self.time[~self.profile].any() or self.pooled[~self.profile].any():
            raise ValueError("Unmasked auxiliary")
        self.x["W"] = np.c_[self.x["B"], self.pooled]
        self.b["W"] = self.b["B"]
