"""Exploratory 2 × 2 mechanism check on the original unstable trip bank."""

import xml.etree.ElementTree as ET
from statistics import pstdev

from .experiment import run
from .geometry import ROOT, REPORT, table
from .replay import summarize


def trips(path):
    return {v.get("id"): dict(v.attrib) for v in ET.parse(path / "trips.xml").findall("tripinfo")}


def run_check():
    city = ROOT / "layer_a_range" / "rostov_on_don_rostov_na_donu__russia"
    source = city / "inbound_1000_101" / "routes.xml"
    output = ROOT / "rostov_drivers"
    output.mkdir(exist_ok=False)
    results = []
    for disable_sigma in (False, True):
        routes = ET.parse(source)
        if disable_sigma:
            routes.getroot().insert(0, ET.Element("vType", id="DEFAULT_VEHTYPE", sigma="0"))
        route_path = output / "no_sigma.xml" if disable_sigma else source
        if disable_sigma:
            routes.write(route_path)
        for fixed in (False, True):
            for seed in range(101, 106):
                mode = ("sigma0" if disable_sigma else "sigma_default") + (
                    "_fixed" if fixed else "_variable"
                )
                original = ROOT / "rostov_replay" / f"right_before_left_{seed}"
                folder = output / f"{mode}_{seed}"
                folder.mkdir()
                run(
                    folder,
                    "sumo",
                    [
                        "-n",
                        str((city / "base.net.xml").resolve()),
                        "-r",
                        str(route_path.resolve()),
                        "--seed",
                        str(seed),
                        "--time-to-teleport",
                        "-1",
                        "--tripinfo-output",
                        "trips.xml",
                        "--tripinfo-output.write-unfinished",
                        "--statistic-output",
                        "stats.xml",
                        "--end",
                        "7200",
                        "--no-step-log",
                        "--xml-validation",
                        "never",
                        "--fcd-output",
                        "final.xml",
                        "--device.fcd.begin",
                        "7199",
                        *(["--default.speeddev", "0"] if fixed else []),
                    ],
                    timeout=900,
                )
                stats = ET.parse(folder / "stats.xml")
                state = ET.parse(folder / "final.xml").findall(".//vehicle")
                row = summarize(folder, source, mode, seed, stats, state)
                outcome = trips(folder)
                previous = trips(original)
                if row["loaded"] != 914 or row["collisions"] or row["teleports"]:
                    raise ValueError("Replay incident or missing trips")
                if not fixed and not disable_sigma and outcome != previous:
                    raise ValueError("Exact replay differed")
                factors = {key: t["speedFactor"] for key, t in outcome.items()}
                if fixed and not all(float(s) == 1 for s in factors.values()):
                    raise ValueError("Unexpected speed factor")
                if not fixed and any(factors[k] != previous[k]["speedFactor"] for k in factors):
                    raise ValueError("Speed factors changed")
                row["speed_factor_sd"] = pstdev(map(float, factors.values()))
                results.append(row)
                print(mode, seed, row["running"], round(row["points"], 2), flush=True)
    table(REPORT / "reliability_drivers.csv", results)


if __name__ == "__main__":
    run_check()
