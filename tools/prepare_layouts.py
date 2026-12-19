"""Rebuild or verify the frozen 72-parent synthetic input set for integration tests."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atlus.simulation.designs_v2 import build
from atlus.simulation.layout_networks_v2 import INPUT, LAYOUT_HASH, layouts


def verify(directory):
    digest = sha256((directory / "manifest.json").read_bytes()).hexdigest()
    if digest != LAYOUT_HASH:
        raise ValueError(f"Unexpected layout manifest {digest}")
    for name, expected in checksums():
        if sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Layout mismatch in {name}")


def checksums():
    records = Path(__file__).with_name("layouts.sha256").read_text(encoding="ascii").splitlines()
    pairs = [line.split() for line in records]
    if len(pairs) != 72 or len({name for _, name in pairs}) != 72:
        raise ValueError("Expected 72 unique layout parents")
    for digest, name in pairs:
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError(name)
        yield name, digest


def main():
    if not INPUT.exists():
        INPUT.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=INPUT.parent) as scratch:
            candidate = Path(scratch) / "parents"
            build(candidate)
            manifest = candidate / "manifest.json"
            manifest.write_bytes(manifest.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            verify(candidate)
            candidate.rename(INPUT)
    verify(INPUT)
    list(layouts())
    print("Verified 72 parents and 360 drawing identities.")


if __name__ == "__main__":
    main()
