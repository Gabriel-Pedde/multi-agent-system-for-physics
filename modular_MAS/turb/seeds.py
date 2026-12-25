"""
Round-0 seed closures for the algebraic-turbulence campaign.

NOTHING HERE IS AN ANSWER KEY. The rediscovery targets are the effective C_mu
the channel data implies (~0.057 in the log layer, drifting with Reynolds
number), the Re_t damping that the a-posteriori gate needs, and the T2/T3
structure that the normal-stress gates need. No seed carries any of them:

  * the constant seed uses -0.1, a round number, NOT the ~-0.057 the data
    selects -- a seed sitting on the anchor value would make `shear_log` a
    lookup rather than a measurement;
  * no seed depends on `ret` at all, so the Reynolds-number damping that
    `loglaw` and `shear_all` require is entirely unproposed;
  * the one seed that touches g2/g3 does so with the WRONG SIGN (see below).

channel.SOLVABILITY_WITNESS -- a closure known to clear all eight gates -- is
deliberately NOT imported here, and must never be seeded. It exists to prove the
gate set is satisfiable, not to hand the pool the result.

The seeds exist to give the tournament a working substrate: closures that
compile, produce a physical velocity profile, and demonstrate each DSL idiom
once, with distinct failure modes to push off.

  * constant_cmu     -- the linear eddy-viscosity (Boussinesq) form with a round
    constant. The minimal admissible substrate: it solves, it has a velocity
    profile, and it fails the shear, normal, loglaw and realizability gates. The
    starting point, not a bet.

  * shear_limited    -- the same with a shear-limiting denominator, so the
    sigma-dependence idiom is demonstrated and the pool contains one closure
    that satisfies off-data realizability. Its coefficients are round numbers,
    it still ignores Re_t entirely, and it MISSES the anchor gate. That last
    point needed care: the obvious first choice, -0.1/(1+0.05 sigma^2), happens
    to pass through ~-0.056 at log-layer shear and so cleared `shear_log` more
    comfortably than the best tuned constant does -- a seed that would have
    handed over the rediscovery target by coincidence.

  * normal_demo      -- constant_cmu plus constant g2 and g3, so the
    normal-stress channels are exercised end to end. Its signs drive b11 and b22
    the WRONG WAY relative to the data, so it scores worse on the normal gates
    than leaving them at zero: a worked example of the machinery, not a
    candidate. It is here so the pool shows the T2/T3 idiom rather than leaving
    the whole normal sector syntactically undemonstrated.
"""

from __future__ import annotations

from .closure import CHANNELS, clamp_spec

# No seed is a known-good reference: every gate here is open, so the
# known-demotion tier (core/ranking.py) is inert by design for this problem. A
# closure that lands on the right structure is a discovery, not a clone.
REFERENCE_FAMILIES: tuple[str, ...] = ()


def _spec(**channels: str) -> dict:
    """A seed spec in canonical form. Seeds bypass the plugin's clamp when the
    orchestrator admits them, so parse here instead: a typo in a seed must raise
    now rather than silently flow a channel to zero."""
    spec = {c: channels.get(c, "0") for c in CHANNELS}
    clean, notes = clamp_spec(spec)
    if notes:
        raise ValueError(f"invalid seed closure: {notes}")
    return clean


def seed_specs() -> list[dict]:
    """Round-0 hypotheses (origin='seed' is added by the orchestrator)."""
    return [
        {
            "family": "constant_cmu",
            "spec": _spec(g1="-0.1"),
            "rationale": (
                "Minimal admissible substrate: a single constant coefficient on "
                "the eddy-viscosity direction T1, no dependence on either "
                "invariant, no normal-stress content. It solves and produces a "
                "velocity profile; the value 0.1 is a round starting number, not "
                "a calibration."
            ),
        },
        {
            "family": "shear_limited",
            "spec": _spec(g1="-0.12/(1+0.02*sig**2)"),
            "rationale": (
                "The same coefficient made to fall with the shear parameter, so "
                "the anisotropy saturates instead of growing without bound. "
                "Demonstrates the sigma-dependence idiom and gives the pool one "
                "closure that stays realizable away from the data; still says "
                "nothing about Reynolds-number dependence."
            ),
        },
        {
            "family": "normal_demo",
            "spec": _spec(g1="-0.1", g2="0.01", g3="-0.01"),
            "rationale": (
                "Exercises the T2 and T3 channels end to end so the normal-stress "
                "idiom is demonstrated syntactically. Its signs move b11 and b22 "
                "the wrong way relative to the data, making it score worse on the "
                "normal gates than g2 = g3 = 0 -- a worked example of the "
                "machinery, not a candidate."
            ),
        },
    ]
