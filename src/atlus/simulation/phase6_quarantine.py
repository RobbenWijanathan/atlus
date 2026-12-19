"""Reproduce runtime warnings unchanged and identify whole groups for exclusion."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
from .phase6_campaign import OUT, ROOT, read, freeze
from .phase6_replay import simulate
from .phase6_publish import combine, read_events


def owners(jobs, index, high):
    result = {}
    for row in read(ROOT / "panel/index.json")["rows"]:
        if row["real"]:
            continue
        key = row["key"]
        for x in [high[key], key] if row["profile"] else [key]:
            for digest in index[x]:
                if digest in result:
                    raise ValueError("Duplicated bank")
                result[digest] = row["group"]
    for k, v in jobs.items():
        if v["real"]:
            result[k] = v["city"]
    if set(result) != set(jobs):
        raise ValueError("Missing owner")
    return result


def reproduce(jobs, failures):
    if not failures:
        raise ValueError("No quarantines")
    for k, v in failures.items():
        if not v["error"].startswith(('ValueError("SUMO warnings', "ValueError('SUMO warnings")):
            raise ValueError("Unexpected failure " + v["error"])
        with TemporaryDirectory(dir=OUT) as tmp:
            try:
                simulate(jobs[k], Path(tmp))
            except ValueError as err:
                if repr(err) != v["error"]:
                    raise ValueError("Inconsistent warning " + k) from err
                log = (Path(tmp) / "sumo.log").read_text()
                freeze(
                    OUT / ("warning-" + k + ".json"), dict(digest=k, warning=log, error=v["error"])
                )
                print(k, log[:320], flush=True)
            else:
                raise ValueError("Nonreproducible failure " + k)


if __name__ == "__main__":
    extra = read(OUT / "supplement.json")
    jobs, index = combine(read(OUT / "manifest.json"), extra)
    failed = {k: e for k, e in read_events().items() if "error" in e}
    reproduce(jobs, failed)
