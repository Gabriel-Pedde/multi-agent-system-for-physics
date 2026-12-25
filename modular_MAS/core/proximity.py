"""
Proximity / deduplication.

Prevents the pool from filling with reparametrisations of the same physics.
Hypotheses are compared *numerically* via Problem.fingerprint: two hypotheses
realising the same physical configuration produce allclose fingerprint vectors
regardless of how their specs are written. The lower-score representative is
kept; the pool is then capped to its top-K by the deterministic score order.
Reference yardstick seeds (Problem.is_reference) are exempt from the cap and
demoted rather than dropped, and hypotheses born within the last few rounds are
exempt too (birth immunity), so a structurally new bet is not deleted for the
score it costs before anyone has evolved it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .hypothesis import Hypothesis, active, prune
from .problem import Problem
from .ranking import match_key

BIRTH_IMMUNITY = 2      # rounds a newborn hypothesis survives the pool cap


def _close(a: np.ndarray, b: np.ndarray, rtol: float) -> bool:
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=1e-9)


def matches_any(hyp: Hypothesis, references: Sequence[Hypothesis],
                problem: Problem) -> bool:
    """True if `hyp` realises the same physics as any reference hypothesis.
    The supervisor uses it to reject a clone of a seed as a spurious 'discovery'."""
    fp = problem.fingerprint(hyp)
    if fp is None:
        return False
    for ref in references:
        rfp = problem.fingerprint(ref)
        if rfp is not None and _close(fp, rfp, problem.fingerprint_rtol):
            return True
    return False


def tag_known(pool: list[Hypothesis], problem: Problem) -> None:
    """Flag every active hypothesis that merely reparametrises a reference seed.
    Sets hyp["known"] in place (read by ranking.match_key)."""
    pool_active = active(pool)
    refs = [h for h in pool_active if problem.is_reference(h)]
    for h in pool_active:
        h["known"] = problem.is_reference(h) or matches_any(h, refs, problem)


def deduplicate(pool: list[Hypothesis], problem: Problem, max_pool: int,
                round_now: int | None = None, immunity: int = BIRTH_IMMUNITY) -> int:
    """Prune near-duplicates (keep the lower score), then cap the pool to top-K.

    References lead the pass — a clone is pruned in favour of the reference —
    and are exempt from the cap. Mutates `status` in place; returns the number
    pruned this call.

    BIRTH IMMUNITY reserves the pool's overflow slots for novelty: a hypothesis
    created within the last `immunity` rounds survives the top-K cap even when
    it ranks below it (duplicates are still pruned — immunity protects new
    physics, not re-runs of old physics). Without it the cap is a same-round
    death sentence for every structurally new bet: a pivot away from an
    exhausted basin costs score BEFORE it can be evolved, so the supervisor's
    own pivot instruction ("even at a temporary score cost") asks for proposals
    the very next proximity pass deletes. Immune survivors are themselves capped
    at max_pool, so the pool stays bounded by 2*max_pool.
    """
    survivors = sorted(
        active(pool),
        key=lambda h: (not problem.is_reference(h), match_key(h, problem)),
    )
    pruned = 0
    kept: list[tuple[Hypothesis, np.ndarray | None]] = []
    for hyp in survivors:
        fp = problem.fingerprint(hyp)
        twin = next(
            (k for k, kfp in kept
             if fp is not None and kfp is not None
             and _close(fp, kfp, problem.fingerprint_rtol)),
            None,
        )
        if twin is not None:
            prune(hyp, f"same physics as {twin['id']} ({twin.get('family')})")
            pruned += 1
        else:
            kept.append((hyp, fp))
    overflow = [h for h, _ in kept if not problem.is_reference(h)][max_pool:]
    immune = 0
    for hyp in overflow:                    # cap NON-reference hypotheses to the top-K
        young = (round_now is not None and immunity > 0
                 and hyp.get("round_created", 0) > round_now - immunity)
        if young and immune < max_pool:
            immune += 1                     # novelty slot: too young to be judged
            continue
        prune(hyp, f"outside the top-{max_pool} pool cap")
        pruned += 1
    if immune:
        print(f"[proximity] {immune} newborn hypotheses kept past the cap "
              f"({immunity}-round birth immunity)")
    return pruned
