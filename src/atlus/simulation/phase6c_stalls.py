"""Instrument only the already observed development standstills. No fitting or holdout access."""

from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import zipfile
from .experiment import run
from .phase6_campaign import read, sha, freeze

A = Path("dataset/outputs/r4p6a")
DEST = A.parent / "r4p6c/diagnosis"


def snapshot(h, score):
    original = A / "banks" / (h + ".zip")
    if sha(original) != score["sha"]:
        raise ValueError("Development record drift")
    path = DEST / (h + ".xml")
    if path.exists():
        return
    with TemporaryDirectory(dir=DEST) as folder, zipfile.ZipFile(original) as z:
        wd = Path(folder)
        for name in ["base.net.xml", "drivers.xml"]:
            (wd / name).write_bytes(z.read(name))
        args = score["args"] + [
            "--fcd-output",
            "final.xml",
            "--device.fcd.begin",
            str(score["end"] - 121),
            "--device.fcd.period",
            "60",
            "--fcd-output.max-leader-distance",
            "25",
        ]
        stat = run(wd, "sumo", args, timeout=1800)
        before = ET.fromstring(z.read("trips.xml"))
        after = ET.parse(wd / "trips.xml").getroot()

        def attrs(root):
            return [{k: v for k, v in x.attrib.items() if k != "devices"} for x in root]

        if stat["warnings"] or attrs(before) != attrs(after):
            print((wd / "sumo.log").read_text()[:300], len(before), len(after), flush=True)
            for b, a in zip(before, after):
                if attrs([b]) != attrs([a]):
                    print(
                        {k: (v, a.get(k)) for k, v in b.attrib.items() if v != a.get(k)}, flush=True
                    )
                    break
            raise ValueError("Instrumented replay changed trips")
        frames = ET.parse(wd / "final.xml").getroot()
        if len(frames) != 3 or len(frames[-1]) != score["active"]:
            raise ValueError(
                "Invalid frame coverage " + str([(x.get("time"), len(x)) for x in frames])
            )
        (wd / "final.xml").replace(path)


def run_all():
    DEST.mkdir(parents=True, exist_ok=True)
    scores = read(A / "verified.json")
    jobs = [
        (h, scores[h])
        for r in read(A / "panel/index.json")["rows"]
        if r["real"]
        for h in r["bank_ids"][1]
        if scores[h]["state"] == "standstill"
    ]
    if len(jobs) != 16:
        raise ValueError("Unexpected cohort")
    for i, (h, score) in enumerate(jobs, 1):
        snapshot(h, score)
        print(i, flush=True)
    freeze(DEST / "frames.json", {h: sha(DEST / (h + ".xml")) for h, _ in jobs})


if __name__ == "__main__":
    run_all()
