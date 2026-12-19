"""Run a fresh E0 network comparison from the repository root."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess

from atlus.data import file_hash, write_json
from .experiment import binary, experiment
from .network import extract, validate_site


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path("configs/simulation/kingsland.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    site = json.loads(args.site.read_text(encoding="utf8"))
    validate_site(site)
    tools = {}
    for tool in ("sumo", "netconvert", "duarouter"):
        exe = binary(tool)
        tools[tool] = subprocess.check_output([str(exe), "--version"], text=True).splitlines()[0]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    files = [
        args.site,
        Path("requirements-simulation.txt"),
        Path(__file__).parent.parent / "data.py",
        *Path(__file__).parent.glob("*.py"),
    ]
    manifest = dict(
        site=site,
        tools=tools,
        python=platform.python_version(),
        packages={p: version(p) for p in ("eclipse-sumo", "sumolib", "osmium", "pyproj")},
        inputs={str(f): file_hash(f) for f in files},
    )
    write_json(output / "inputs.json", manifest)
    source = output / "corridor.osm"
    manifest["objects"] = extract(site, source)
    for name in ["N0", "N1"]:
        result = experiment(site, source, output / name, name == "N1")
        manifest[name] = result
        print(
            name,
            result["junction_types"],
            result["probes"]["arrived"],
            "arrivals",
            result["faults"],
        )
    manifest["outputs"] = {
        f.relative_to(output).as_posix(): file_hash(f) for f in output.rglob("*") if f.is_file()
    }
    manifest["passed"] = all(manifest[key]["passed"] for key in ("N0", "N1"))
    write_json(output / "manifest.json", manifest)
    if not manifest["passed"]:
        raise SystemExit("E0 failed. Inspect manifest.json and the movement reports.")


if __name__ == "__main__":
    main()
