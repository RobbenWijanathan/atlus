"""Development interface. Resolve infrastructure once, before demand or simulation results."""
from dataclasses import dataclass,replace
from tempfile import TemporaryDirectory

from .graph_v2 import Graph
from .policy_v2 import Policy
from .r4_3c_controls import RULES,generate,preserve,settings,digest,convert,phase_keys,signal_ids
from .r4_3c_guard import infrastructure,protect
from .r4_3c_rotation import align_parent,turn


@dataclass(frozen=True)
class Scenario:
    graph: Graph
    policy: Policy
    rule: str
    turns: int
    changed: frozenset = frozenset()

    @property
    def key(self):
        return digest((self.graph.digest,settings(self.policy)))

    @property
    def speed_classes(self):
        return tuple(sorted(set(self.policy.speeds_kmh)))


def scenarios(parent,*,unoriented_square=False,diagnostics=False):
    """Yield distinct controls. Use local metric coordinates in the supplied reference frame.

    Unoriented mode requires a square centered on the origin, with generated demand in
    the chosen frame. Never apply it independently to edited drawings or observed trips.
    """
    g,k = align_parent(parent) if unoriented_square else (parent,0)
    seen = set()
    for rule in RULES:
        p = infrastructure(g,rule)
        if not diagnostics:
            # Keep priority and spaced controls. Require actual speed diversity for the
            # hierarchy, mixed priority for stops and a signal for timing interventions.
            if rule in ('equal','PFR'):
                continue
            if rule in ('PHA','combined') and len(set(p.speeds_kmh))<2:
                continue
            if rule=='TFA' and 'priority_stop' not in p.junctions:
                continue
            if rule in ('spaced','short','combined') and not signal_ids(p):
                continue
        s = Scenario(g,p,rule,k)
        if s.key not in seen:
            seen.add(s.key)
            yield s


def edit_scenario(parent,child,*,regenerate=False):
    """Child must be in the original local metric frame, including structural turn bans."""
    g = turn(child,parent.turns) if parent.turns else child
    rule = parent.rule
    if regenerate:
        return Scenario(g,infrastructure(g,rule),rule,parent.turns)
    p,changed = preserve(parent.graph,g,parent.policy,generate(g,rule))
    if rule in ('PFR','combined'):
        p = protect(g,p,changed)
    # Recompute sign applicability from inherited priorities at changed junctions.
    if rule=='TFA':
        junctions = list(p.junctions)
        for i in changed:
            mixed = len({p.priorities[j] for j in g.incoming[i]})>1
            junctions[i] = 'priority_stop' if mixed else 'priority'
        p = replace(p,junctions=tuple(junctions))
    return Scenario(g,p,rule,parent.turns,frozenset(changed))


def compile_scenario(s,folder,*,parent=None):
    """Check compiled junction and phase semantics before using an edited network."""
    if s.changed and parent is None:
        raise ValueError('Require the original signal program')
    if parent is not None and (parent.rule!=s.rule or parent.turns!=s.turns
                               or parent.graph.nodes!=s.graph.nodes):
        raise ValueError('Incompatible parent')
    stats,phases = convert(s.graph,s.policy,folder)
    if parent is not None:
        with TemporaryDirectory() as tmp:
            _,prior = convert(parent.graph,parent.policy,tmp)
        def stable(g,program):
            excluded = {g.nodes[j] for j in s.changed}
            return {k:v for k,v in phase_keys(g,program).items() if k[0] not in excluded}
        if stable(parent.graph,prior)!=stable(s.graph,phases):
            raise ValueError('Signal phase changed at an inherited junction')
    return stats,phases
