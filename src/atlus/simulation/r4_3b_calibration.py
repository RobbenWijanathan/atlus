"""Fixed development workloads for a parent and its edits, independent of the edit outcome."""

from dataclasses import dataclass

from .r4_demand import sample
from .r4_3b import GRID, PATTERNS


@dataclass(frozen=True)
class Calibration:
    workload: str
    loads: tuple
    tested_width: bool
    reference: str = "offered_requests_per_hour"


def calibration(parent, workload, *, priority_extension=False):
    """Widths refer only to the two tested squares. This flag never certifies an unseen drawing."""
    if workload not in PATTERNS:
        raise ValueError("Unsupported journey pattern")
    if priority_extension and workload != "inbound":
        raise ValueError("The high priority-only extension applies to inbound traffic")
    if workload == "inbound":
        loads = GRID + ((3000, 4000) if priority_extension else ())
    else:
        loads = (125, 1000, 2000, 4000)
    tested = parent.km2 in (6.25, 25.0) and parent.polygon.equals(parent.polygon.envelope)
    x, y, u, v = parent.polygon.bounds
    tested = (
        tested
        and u - x == v - y
        and (workload != "inbound" or parent.anchor == ((x + u) / 2, (y + v) / 2))
    )
    return Calibration(workload, loads, tested)


def paired_stream(parent, workload, seed, *, priority_extension=False):
    """Call once per bank. Pass each immutable request array to both designs."""
    spec = calibration(parent, workload, priority_extension=priority_extension)
    for n in spec.loads:
        offers = sample(parent, workload, seed, n)
        for a in (offers.xy, offers.strata, offers.scheduled, offers.speeds):
            a.setflags(write=False)
        yield n, offers
