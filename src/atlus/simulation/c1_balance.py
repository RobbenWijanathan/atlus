"""C1 training-only source weighting, with an immutable panel and unchanged validation."""

from collections import Counter
import json
from pathlib import Path
from .c1_train import Dataset as Original, fit, sha


def policy():
    return dict(real=0.5, synthetic=0.5, implementation=sha(Path(__file__)))


class Dataset(Original):
    def __init__(self, panel):
        super().__init__(panel)
        if json.loads((self.panel / "panel.json").read_bytes()).get("source_weights") != policy():
            raise ValueError("Source weighting or implementation changed")
        groups = {}
        idx = self.splits["train"]
        for i in idx:
            r = self.rows[i]
            if r["kind"] not in ("crop", "full", "synthetic"):
                raise ValueError("Unknown source")
            source = "synthetic" if r["kind"] == "synthetic" else "real"
            if groups.setdefault(r["group"], source) != source:
                raise ValueError("Group spans sources")
        counts = Counter(groups.values())
        if len(counts) != 2:
            raise ValueError("Source weighting requires both training sources")
        # Original gives each group 1/G mass and divides it among its drawings.
        # Replace 1/G with 1/(2 G_source). batch() still divides by target count.
        for i in idx:
            source = groups[self.rows[i]["group"]]
            self.weights[i] *= len(groups) / (2 * counts[source])


if __name__ == "__main__":
    import sys

    panel, kind, folder = sys.argv[1:]
    fit(Dataset(panel), kind, 71, folder)
