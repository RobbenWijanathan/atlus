"""Recover previously failed cases without sharing the active worker scratch area."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import ann_v2_r3_sumo as panel


def main():
    root = panel.OUT
    spec = json.loads((root / "spec.json").read_bytes())
    if (
        panel.REGISTRY != spec["registries"]
        or any(panel.sha(panel.binary(k)) != v for k, v in spec["binaries"].items())
        or any(
            panel.sha(Path(panel.__file__).with_name(k + ".py")) != v
            for k, v in spec["code"].items()
        )
    ):
        raise ValueError("Campaign mismatch")
    failed = set(json.loads((root / "progress.json").read_bytes())["failed"])
    for row in panel.jobs():
        if row["case"] not in failed:
            continue
        target = root / "done" / (panel.basename(row) + ".zip")
        if not target.exists():
            with TemporaryDirectory(dir=root) as folder:
                try:
                    panel.OUT = Path(folder)
                    for part in ("scratch", "done", "errors"):
                        (panel.OUT / part).mkdir()
                    if panel.execute(row) is None:
                        raise RuntimeError(next((panel.OUT / "errors").glob("*.txt")).read_text())
                    src = panel.OUT / "done" / target.name
                    panel.verify(src, row)
                    try:
                        if os.name == "nt":
                            src.rename(target)  # Windows refuses existing targets
                        else:
                            os.link(src, target)
                    except FileExistsError:
                        pass
                finally:
                    panel.OUT = root
        panel.verify(target, row)
        print("verified", row["case"], flush=True)


if __name__ == "__main__":
    main()
