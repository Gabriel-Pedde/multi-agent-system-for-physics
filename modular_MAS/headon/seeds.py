"""
Round-0 seed ansaetze for the head-on binary metric campaign.

The seeds exist to give the tournament a working substrate -- a metric that
evaluates, the channel DSL demonstrated in every sector, and distinct failure
modes to push off -- never a partial answer key.

Nothing here is a reference champion: `REFERENCE_FAMILIES` is empty, so the
known-demotion tier of core/ranking.py is inert by design. In particular the
one-body ANCHOR (boosted harmonic Schwarzschild, the exact metric of a single
freely moving mass) is deliberately NOT seeded even though the evaluator knows
it: seeds 2 and 3 each capture half of it -- the nonlinearity without the
motion, and the motion without the nonlinearity -- so combining them is the
first thing the tournament has to do for itself.

  * linear_superposition -- superposed linearised (Newtonian) fields. The
    minimal admissible substrate: it evaluates, and it closes `newtonian`,
    `pn1_g0i` and `pn1_gij` because those three coefficients happen to carry no
    nonlinear and no interaction content at all. Everything else fails.

  * static_harmonic_pair -- two EXACT static harmonic Schwarzschild fields
    superposed: the full nonlinear tower in G m_a/(c^2 r_a), no velocity. It
    fixes the static self terms at every order and is blind to motion.

  * boosted_linear -- the opposite bet: linear in G but EXACT in v/c, the
    boosted linearised field of each body. It fixes every O(G) term at every
    order and is blind to nonlinearity.

  * interaction_demo -- linear_superposition plus two m1*m2 channels, one
    scalar and one tensor, so the machinery of the interaction sector (the
    frontier) is exercised end to end. Both are signed so that they move their
    residuals the WRONG way (pn1_g00 1.00 -> 1.58, pn2_gij 1.00 -> 1.24), which
    is checked below: a worked example of how an interaction channel is
    written, deliberately not a partial answer.
"""

from __future__ import annotations

from .ansatz import clamp_spec

REFERENCE_FAMILIES: tuple[str, ...] = ()

# Shorthands reused across the seeds, written in the channel DSL alphabet.
_U = "(G*m1/(r1*c**2))"                                   # G m1 / (c^2 r1)
_GAM = "(1/sqrt(1 - v1sq/c**2))"                          # Lorentz factor of body 1
_RP = f"(r1*sqrt(1 + {_GAM}**2*n1v1**2/c**2))"            # rest-frame distance


def _spec(channels: dict) -> dict:
    """A seed spec, parsed through the same DSL the plugin clamps with, so a
    typo in a seed raises here instead of silently degrading to a zero channel."""
    spec, dropped = clamp_spec(channels)
    if dropped or len(spec) != len(channels):
        raise ValueError(f"invalid seed channel(s): {dropped}")
    return spec


_LINEAR = {
    "g00": f"2*{_U}",
    "giso": f"2*{_U}",
    "V_v1": "-4*G*m1/(r1*c**3)",
}


def seed_specs() -> list[dict]:
    """Round-0 hypotheses (origin='seed' is added by the orchestrator)."""
    return [
        {
            "family": "linear_superposition",
            "spec": _spec(_LINEAR),
            "rationale": (
                "The minimal admissible substrate: each body contributes its "
                "linearised static field, superposed. It carries no "
                "nonlinearity and no interaction, so it is the baseline every "
                "structural bet has to beat, not a bet itself."
            ),
        },
        {
            "family": "static_harmonic_pair",
            "spec": _spec({
                "g00": f"2*{_U}/(1 + {_U})",
                "giso": f"(1 + {_U})**2 - 1",
                "T_n1n1": f"{_U}**2*(1 + {_U})/(1 - {_U})",
            }),
            "rationale": (
                "Two EXACT static harmonic Schwarzschild fields superposed: "
                "the full nonlinear tower in G m_a/(c^2 r_a), resummed rather "
                "than truncated. It fixes the static self terms at every order "
                "and is blind to motion -- the nonlinearity half of the bet."
            ),
        },
        {
            "family": "boosted_linear",
            "spec": _spec({
                "g00": f"(2*G*m1/(c**2*{_RP}))*(2*{_GAM}**2 - 1)",
                "giso": f"2*G*m1/(c**2*{_RP})",
                "V_v1": f"-4*G*m1*{_GAM}**2/(c**3*{_RP})",
                "T_v1v1": f"4*G*m1*{_GAM}**2/(c**4*{_RP})",
            }),
            "rationale": (
                "The opposite bet: linear in G but EXACT in v/c. Each body "
                "carries the boosted linearised field, h~^{mu nu} = 4 G m u^mu "
                "u^nu/(c^4 r'), with r' the Lorentz-contracted separation. It "
                "fixes every O(G) term at every PN order and is blind to "
                "nonlinearity -- the motion half of the bet."
            ),
        },
        {
            "family": "interaction_demo",
            "spec": _spec({
                **_LINEAR,
                "g00": f"2*{_U} + 3*G**2*m1*m2/(c**4*r12**2)",
                "T_n1n2": "-2*G**2*m1*m2/(c**4*r1*r2)",
            }),
            "rationale": (
                "Machinery demonstration for the frontier: two m1*m2 channels "
                "wired end to end, one scalar and one tensor. Neither structure "
                "occurs in the true metric and both are signed to move their "
                "residuals the wrong way -- a worked example of how the "
                "interaction sector is written, not a candidate."
            ),
        },
    ]


if __name__ == "__main__":
    # Every seed must evaluate, none may pass, and no two may be the same
    # physics -- proximity prunes duplicates, so a round-0 pool with a twin in
    # it starts a size short. (Distinct GATE SETS are not the test: at round 0
    # almost everything fails, so the seeds are distinguished by their residual
    # profiles and mechanisms, not by which gates they miss.) The demo must
    # also stay a DEMO: if a later edit made its interaction terms helpful it
    # would become a partial answer key.
    import numpy as np

    from .ansatz import evaluate_ansatz, fingerprint_of
    from .reference import DEFAULT_CONSTANTS

    evals = {s["family"]: evaluate_ansatz(s["spec"], DEFAULT_CONSTANTS)
             for s in seed_specs()}
    def _res(value) -> str:             # None = withheld, precondition still open
        return f"{'n/a':>12s}" if value is None else f"{value:12.4f}"

    gates = list(next(iter(evals.values()))["residuals"])
    print(f"{'':22s} " + " ".join(f"{g:>12s}" for g in gates) + "     score")
    for family, ev in evals.items():
        print(f"{family:22s} "
              + " ".join(_res(ev["residuals"][g]) for g in gates)
              + f" {ev['score']:9.4f}")

    results = {
        "every seed evaluates": all(e["ok"] and all(e["checks"].values())
                                    for e in evals.values()),
        "no seed passes (none is an answer key)":
            not any(e["passed"] for e in evals.values()),
        "no two seeds are the same physics": all(
            not np.allclose(fingerprint_of(a), fingerprint_of(b),
                            rtol=1e-6, atol=1e-9)
            for i, a in enumerate(evals.values())
            for b in list(evals.values())[i + 1:]),
        "interaction_demo moves its residuals the WRONG way": (
            evals["interaction_demo"]["residuals"]["pn1_g00"]
            > evals["linear_superposition"]["residuals"]["pn1_g00"]
            and evals["interaction_demo"]["residuals"]["pn2_gij"]
            > evals["linear_superposition"]["residuals"]["pn2_gij"]),
    }
    print()
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    raise SystemExit(0 if all(results.values()) else 1)
