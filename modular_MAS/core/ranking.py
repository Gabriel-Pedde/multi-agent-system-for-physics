"""
Ranking — the selection signal.

The validity measure for the ranking done here is *deterministic*: 
Problem.evaluate returns a score that is an absolute total order — 
pool-independent, noise-free, persistent across rounds — so we select on it directly.

Tiers (within each, fewest missed gates first, then the score — or, for a problem
that declares Problem.integrity_gates, fewest of THOSE first, then the score, then
the rest; see match_key):
  0  admissible & NEW      — physically admissible and not a reparametrisation
                             of a known reference seed
  1  admissible & KNOWN    — merely reproduces a reference yardstick; kept but
                             demoted so it yields the exemplar/evolution slots
  2  physics-violating     — Problem.admissible says no refinement of this
                             hypothesis is admissible physics
  3  failed                — did not evaluate

The `known` flag is set by proximity.tag_known. Demoting known champions is what
turns the loop from "rediscover the textbook answer" into "cultivate the best
genuinely-new configuration".
"""

from __future__ import annotations

from .hypothesis import Hypothesis, active
from .problem import Problem


def match_key(hyp: Hypothesis, problem: Problem) -> tuple:
    """Total order over hypotheses; lower is better.

    Within a tier the number of MISSED gates leads and the score only breaks ties:
    the score is a weighted sum, so without this a child could rank above its parent
    while passing strictly fewer gates (buying a little of one condition by pushing
    another back over its tolerance). Problems whose evaluation carries no gates are
    unaffected — they tie at zero missed and order by score exactly as before.

    UNLESS the problem declares Problem.integrity_gates, which asserts that its
    score is tier-lexicographic and names the gates that score cannot see. Then
    only those lead, the score follows, and the rest — already encoded in the
    score, order by order — demote to a tie-break. The guardrail above is aimed at
    a weighted sum; a lexicographic score does not need it for the gates it
    encodes, and kept in front of one it double-counts them as a step function
    that wins every comparison. The integrity slot also cannot be traded: under a
    flat count such a failure costs one unit and is bought back by two gates
    elsewhere.

    Uniform arity either way: a pool only ever ranks one problem, but ragged
    tuples compare by prefix and that is not a trap worth leaving.
    """
    ev = hyp.get("evaluation") or {}
    if not ev.get("ok"):
        return (3, 0, float("inf"), 0)
    if not problem.admissible(hyp):
        return (2, 0, ev.get("score", float("inf")), 0)
    tier = 1 if hyp.get("known") else 0
    gates = ev.get("gates") or {}
    score = ev.get("score", float("inf"))
    integrity = problem.integrity_gates()
    if not integrity:
        return (tier, sum(1 for passed in gates.values() if not passed), score, 0)
    return (tier,
            sum(1 for g in integrity if not gates.get(g, True)),
            score,
            sum(1 for g, ok in gates.items() if g not in integrity and not ok))


def leaderboard(pool: list[Hypothesis], problem: Problem) -> list[Hypothesis]:
    """Active hypotheses sorted best-first by the deterministic score order."""
    return sorted(active(pool), key=lambda h: match_key(h, problem))
