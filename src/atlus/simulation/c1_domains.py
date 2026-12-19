"""Two independent source-only fits, one reused mixed fit. Evaluate on both validation domains."""

import argparse
from pathlib import Path
import json
from .c1_sources import save
from .c1_transfer import ARMS, source


def subset(panel, arm):
    if arm not in ARMS[:2]:
        raise ValueError(arm)
    doc = json.loads((panel / "panel.json").read_bytes())
    doc.update(arm=arm, records=[r for r in doc["records"] if source(r["kind"]) == arm])
    if "anchor" in doc:
        values = doc["anchor"]["values"]
        doc["anchor"]["values"] = {r["id"]: values[r["id"]] for r in doc["records"]}
    if "protocol" in doc:
        from .c1_protocol import validate

        validate(doc)
    path = panel.with_name(panel.name + "-" + arm)
    path.mkdir(exist_ok=True)
    file = path / "panel.json"
    if file.exists():
        if json.loads(file.read_bytes()) != doc:
            raise ValueError("Panel drift")
    else:
        save(file, doc)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("job", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--kind", choices=("G", "C", "N", "T"), default="G")
    args = cli.parse_args()
    from .c1_experiment import launch

    if args.previous:
        cli.error("Restored runs resolve the matching parent automatically")
    launch(int(args.job.name.removeprefix("fit-")), track="study", arms=ARMS, kinds=[args.kind])
