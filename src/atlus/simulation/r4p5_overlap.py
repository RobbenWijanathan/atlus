"""Independent source-only leakage check. No simulator or protected outcome access."""

import hashlib
import numpy as np
from .r4p5_banks import ROOT, inventory, d


def main():
    owners = {}
    clashes = set()
    counts = {}
    for r in inventory():
        if r["role"] == "excluded":
            continue
        if d.sha(d.Path(r["path"])) != r["sha"]:
            raise ValueError("Source drift")
        center = np.array(r["center"])
        scale = np.array([111320 * np.cos(np.deg2rad(center[1])), 111320])
        seen = set()
        ways = d.osmium.FileProcessor(str(r["path"])).with_locations("sparse_mem_array")
        for w in ways.with_filter(d.osmium.filter.EntityFilter(d.osmium.osm.WAY)):
            if w.tags.get("highway") not in d.MAJOR | d.EXTRA:
                continue
            last = None
            for loc in w.nodes:
                pt = (loc.lon, loc.lat)
                if np.max(np.abs((np.array(pt) - center) * scale)) > 2500:
                    last = None
                    continue
                if last and last != pt:
                    seen.add(w.id)
                    seen.add(tuple(sorted((last, pt))))
                last = pt
        for k in seen:
            other = owners.setdefault(k, r["city"])
            if other != r["city"]:
                clashes.add((other, r["city"]))
        counts[r["city"]] = len(seen)
        print(r["city"], len(seen), flush=True)
    d.freeze(ROOT / "overlap.json", dict(counts=counts, clashes=sorted(clashes)))
    if clashes or len(counts) != 64:
        raise ValueError("Source overlap")


if __name__ == "__main__":
    main()
