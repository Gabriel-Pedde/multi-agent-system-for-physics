"""
The KNOWN answer: the 2PN harmonic-coordinate metric of two point masses, and
the head-on-from-rest configurations it is sampled on.

REFERENCE. Blanchet, Faye & Ponsot, "Gravitational field and equations of
motion of compact binaries to 5/2 post-Newtonian order", Phys. Rev. D 58,
124002 (1998) [arXiv:gr-qc/9804079], eq. (7.2). The metric is a FUNCTIONAL of
the field point x and of the coordinate positions y_a(t) and velocities v_a(t)
of the two bodies at harmonic time t (accelerations already eliminated with the
equations of motion), written as an expression "for body 1" plus its 1 <-> 2
image -- which is exactly how it is assembled here (`_half` + the swapped call),
so the relabelling symmetry is structural rather than transcribed twice.

Only the CONSERVATIVE (even) sector is carried:

    g_00 = -1 + eps^2 A2 + eps^4 A4 + eps^6 A6 + O(eps^7)      eps = 1/c
    g_0i =      eps^3 B3 + eps^5 B5                + O(eps^6)
    g_ij = d_ij + eps^2 C2 + eps^4 C4              + O(eps^5)

with the standard PN bookkeeping: (A2) is Newtonian, (A4, B3, C2) is the 1PN
metric and (A6, B5, C4) the 2PN metric. BFP's 2.5PN radiation-reaction pieces
(eps^5, eps^7 in g_00; eps^6 in g_0i; eps^5 in g_ij) are DROPPED: the odd sector
closes among itself in the near-zone expansion, so the even sector is a
consistent truncation on its own, and this problem grades 1PN and 2PN only.

These are NEAR-ZONE expressions. Individual terms grow with |x| (e.g. the
1PN interaction terms -r1/(2 r12^3) and +r1^2/(2 r2 r12^3), each linear in |x|)
and only their SUM has a sensible large-distance behaviour; the eps^6 block even
leaves a constant behind. Sampling must stay inside the near zone -- see
`field_points` -- and no term-by-term falloff check is meaningful.

CONFIGURATION. Two bodies released from rest at separation `r_release` and
falling head-on along the z axis in the COM frame: y_a purely axial, v_a purely
axial and antiparallel, magnitudes from the Newtonian energy integral
v_rel = sqrt(2GM(1/r12 - 1/r_release)). The kinematics is c-INDEPENDENT: the
1/c expansion is taken of the metric FUNCTIONAL at fixed (y_a, v_a), which is
what makes coefficient-by-coefficient comparison well posed.

WHAT IS VALIDATED (run `python -m modular_MAS.headon.reference`):
  1. one-body limit (m2 = 0) against the EXACT boosted harmonic-Schwarzschild
     metric, expanded in 1/c -- validates every self term (all of O(G), O(G^2),
     O(G^3)) in all three components at 1PN AND 2PN;
  2. the harmonic gauge condition d_nu[sqrt(-g) g^{mu nu}] = 0 order by order
     -- reachable at eps^3, eps^5 in the mu=0 identity and eps^2, eps^4 in the
     mu=i one, which validates g_ij COMPLETELY to 2PN, g_0i COMPLETELY to 2PN
     and g_00 to 1PN (the eps^7 identity that would close g_00 at 2PN needs
     g_0i at eps^7, which BFP does not give). `gauge_coefficients` computes the
     same identity for ANY metric, which is how an ansatz is tested for still
     solving the field equations above the orders it is graded on;
  3. an INDEPENDENT re-derivation of the 1PN g_00 interaction terms from the
     1PN potential V = sum_a G m_a~/r_a + (1/2) d_t^2 sum_a G m_a r_a;
  4. near-zone consistency: the delicately cancelling |x|-growing terms.
So the ONLY part of eq. (7.2) resting on transcription alone is the O(G^2 m1 m2)
and O(G^3 m1^2 m2) block of g_00 at eps^6 -- flagged here rather than assumed.
"""

from __future__ import annotations

import numpy as np

# ── Campaign constants ───────────────────────────────────────────────────────

DEFAULT_CONSTANTS = {
    "G": 1.0,
    "total_mass": 1.0,
    # Mass ratios m1/m2 sampled. q = 1 is the symmetric configuration the
    # literature quotes; q = 3 breaks the 1 <-> 2 degeneracy so that an ansatz
    # cannot pass by getting only the symmetric combination right.
    "mass_ratios": [3.0, 1.0],
    "r_release": 12.0,                      # separation at which the pair is let go
    "separations": [12.0, 9.0, 6.0],        # sampled along the infall (12 = at rest)
    # Generic near-zone points: off-axis and off-plane, so every tensor channel
    # is probed, and >= 5 M from either worldline at every sampled separation.
    "field_points": [[5.0, 0.0, 8.0], [-4.0, 3.0, -7.0], [6.0, -5.0, 1.0],
                     [0.0, 0.0, 15.0], [4.0, 3.0, -2.0], [-8.0, 3.0, 5.0]],
    # Relative-residual gate tolerances. The comparison is between two analytic
    # expressions, so a correct ansatz matches to extractor precision (~1e-12);
    # 1e-6 is loose enough for the numerics and far too tight for "nearly right".
    "tol_newton": 1e-8,
    "tol_1pn": 1e-6,
    "tol_2pn": 1e-6,
    # HELD-OUT orders (eps^6..eps^10 of the exact one-body metric) and the
    # harmonic-gauge identity. The exact closed form sits at ~1e-11 on both and
    # a Laurent polynomial in 1/c truncated at eps^6 sits at 1.0 and ~1e-4
    # respectively, so 1e-6 separates them with orders to spare either side.
    "tol_heldout": 1e-6,
    "tol_gauge": 1e-6,
    # The FRONTIER gauge gate, in units of the truncated 2PN reference's own
    # violation (see reference_gauge_floor), so the reference sits at 1.0 and 0.8
    # demands real structure past the graded orders. For scale (ansatz.py,
    # self-test 7): the exact one-body anchor measures 4.75, and the anchor plus
    # the known 1PN and 2PN interaction blocks 3.24. No known ansatz passes.
    "tol_frontier": 0.8,
    "heldout_weight": 0.5,                  # score weight per held-out PN order
    # `gauge_one_body` carries no score term: ranking.match_key leads on it
    # (headon.problem.integrity_gates) and a quantity that is both a step
    # function ahead of the score and a term inside it is counted twice.
    #
    # `gauge_frontier` DOES, and so is not an integrity gate. As a binary that
    # nothing passes it is a constant: it would rank nothing, and the
    # description-length term would be free to delete the structure that improves
    # it (ansatz.py, self-test 10: 9 DSL nodes cheaper, at a cost of
    # 2.905 -> 3.051 in gauge_frontier).
    #
    # Charged as the fraction of the BARE ANCHOR's own violation still standing,
    # so it is 1.0 for an ansatz with no interaction structure and 0.0 at the
    # gate. The anchor value is measured, not assumed -- self-test 7 prints it.
    # The upper bound on the weight comes from the 2PN tier, where a single
    # correct block moves `order_residual` by only ~0.01 while the frontier term
    # swings 0.02-0.06 (at weight 0.25): above ~0.11, adding the correct
    # T_n12n12 block LOSES on score. Self-test 10 does not cover this: it
    # asserts only on pn1_g00, i.e. the 1PN tier.
    "frontier_weight": 0.1,
    "frontier_anchor": 4.754,
    # Cauchy-circle extraction of the 1/c coefficients (see cauchy_coefficients).
    "eps_radius": 0.5,
    "eps_samples": 48,
    "dl_weight": 2e-4,                      # description-length penalty per DSL node
    # HELD-OUT SAMPLE. Every gate above is measured on `separations` x
    # `mass_ratios` x `field_points` -- and those numbers are printed in the
    # task text, so an expression with enough free structure can be FITTED to
    # them rather than derived. `generalises` grades the same coefficients on a
    # sample that appears in no prompt: a mass ratio that is neither of the
    # graded two, separations BETWEEN the graded ones (so the fit has to
    # interpolate, not just extrapolate), and four field points nowhere near the
    # graded six. A closed form that is right is right here too, at no cost; a
    # fit to 36 numbers per coefficient is not.
    "heldout_mass_ratios": [1.7],
    "heldout_separations": [10.5, 7.5],
    "heldout_field_points": [[3.0, -6.0, 4.0], [-2.0, 5.0, 9.0],
                             [7.0, 2.0, -6.0], [-5.0, -5.0, -5.0]],
    # The gate is on the held-out/graded RATIO, not on an absolute residual: a
    # coefficient the ansatz gets wrong on both grids sits at ~1, so the
    # threshold has to sit above that, and a genuine fit overshoots it by orders
    # of magnitude (measured: 1e6, since it divides by the gate tolerance).
    "tol_generalise": 10.0,
    "generalise_weight": 1.0,               # score weight on the held-out excess
}

MIN_FIELD_DISTANCE = 3.0    # field points must stay this far from both bodies


# ── Head-on-from-rest kinematics ─────────────────────────────────────────────

def head_on_config(constants: dict, q: float, r12: float,
                   test_mass: bool = False) -> dict:
    """One configuration of the head-on infall: masses, axial positions and
    axial velocities in the COM frame, at separation r12 for a pair released
    from rest at `r_release`. `test_mass` zeroes m2 (the one-body sector, where
    the exact solution is boosted Schwarzschild)."""
    G = constants["G"]
    M = constants["total_mass"]
    m1, m2 = M * q / (1.0 + q), M / (1.0 + q)
    r0 = constants["r_release"]
    # Newtonian energy integral; r12 == r0 is the release instant (v = 0).
    v_rel = np.sqrt(max(2.0 * G * M * (1.0 / r12 - 1.0 / r0), 0.0))
    y1 = np.array([0.0, 0.0, +m2 / M * r12])
    y2 = np.array([0.0, 0.0, -m1 / M * r12])
    v1 = np.array([0.0, 0.0, -m2 / M * v_rel])          # bodies approach
    v2 = np.array([0.0, 0.0, +m1 / M * v_rel])
    return {"m1": m1, "m2": 0.0 if test_mass else m2,
            "y1": y1, "y2": y2, "v1": v1, "v2": v2,
            "q": q, "r12": r12, "test_mass": test_mass}


def configurations(constants: dict) -> list[dict]:
    """The graded sample: every (mass ratio, separation) pair, plus the
    one-body (test-mass) configurations that isolate the self sector."""
    out = []
    for q in constants["mass_ratios"]:
        for r12 in constants["separations"]:
            out.append(head_on_config(constants, q, r12))
    for r12 in constants["separations"]:
        out.append(head_on_config(constants, constants["mass_ratios"][0], r12,
                                  test_mass=True))
    return out


def gauge_configurations(constants: dict) -> list[dict]:
    """The subset the harmonic-gauge identity is evaluated on. It costs ~2x a
    coefficient extraction per configuration, so it runs on a middle separation
    for each mass ratio plus one one-body configuration, rather than on the full
    grid: the gauge test is a STRUCTURAL check (does this expression still solve
    the field equations above the fitted orders), and structure does not vary
    from one separation to the next the way a residual does."""
    r12 = constants["separations"][len(constants["separations"]) // 2]
    out = [head_on_config(constants, q, r12) for q in constants["mass_ratios"]]
    out.append(head_on_config(constants, constants["mass_ratios"][0], r12,
                              test_mass=True))
    return out


def heldout_configurations(constants: dict) -> list[dict]:
    """The out-of-sample grid: mass ratios and separations that appear in no
    prompt. Two-body only -- the one-body sector is already held out in ORDER
    (eps^6..eps^10 against the exact solution), which is the stronger check
    there, and it is the interaction sector that can be fitted."""
    return [head_on_config(constants, q, r12)
            for q in constants["heldout_mass_ratios"]
            for r12 in constants["heldout_separations"]]


def field_points(constants: dict) -> np.ndarray:
    """Near-zone field points, shape (P, 3)."""
    return np.asarray(constants["field_points"], float)


def heldout_field_points(constants: dict) -> np.ndarray:
    """The field points of the held-out sample, shape (P, 3). Separate from the
    graded six so that `generalises` varies the spatial dependence too, not only
    the kinematics."""
    return np.asarray(constants["heldout_field_points"], float)


# ── Geometry ─────────────────────────────────────────────────────────────────

def geometry(mA, yA, vA, mB, yB, vB, x) -> dict:
    """Every scalar and basis vector BFP eq. (7.2) is written in, for the
    ordering (A = "body 1", B = "body 2"). x has shape (P, 3); vectors come back
    broadcast to (P, 3) so the tensor channels contract uniformly.

    This is also the ansatz DSL's alphabet: the names below are exactly the
    symbols a hypothesis may use (see ansatz.SCALARS)."""
    x = np.atleast_2d(np.asarray(x, float))
    d1 = x - yA
    d2 = x - yB
    r1 = np.linalg.norm(d1, axis=-1)
    r2 = np.linalg.norm(d2, axis=-1)
    n1 = d1 / r1[:, None]
    n2 = d2 / r2[:, None]
    d12 = np.asarray(yA, float) - np.asarray(yB, float)
    r12 = float(np.linalg.norm(d12))
    n12 = d12 / r12
    v1, v2 = np.asarray(vA, float), np.asarray(vB, float)
    v12 = v1 - v2
    P = x.shape[0]
    bc = lambda u: np.broadcast_to(np.asarray(u, float), (P, 3))
    return {
        # masses (broadcast as scalars)
        "m1": float(mA), "m2": float(mB),
        # distances
        "r1": r1, "r2": r2, "r12": r12 * np.ones(P), "S": r1 + r2 + r12,
        # velocity projections on the field-point directions
        "n1v1": n1 @ v1, "n1v2": n1 @ v2, "n2v1": n2 @ v1, "n2v2": n2 @ v2,
        "n1v12": n1 @ v12, "n2v12": n2 @ v12,
        # velocity projections on the separation direction
        "n12v1": (n12 @ v1) * np.ones(P), "n12v2": (n12 @ v2) * np.ones(P),
        "n12v12": (n12 @ v12) * np.ones(P),
        # velocity invariants
        "v1sq": (v1 @ v1) * np.ones(P), "v2sq": (v2 @ v2) * np.ones(P),
        "v1v2": (v1 @ v2) * np.ones(P), "v12sq": (v12 @ v12) * np.ones(P),
        # direction cosines
        "n1n2": np.sum(n1 * n2, axis=-1),
        "n1n12": n1 @ n12, "n2n12": n2 @ n12,
        # basis vectors, shape (P, 3)
        "_n1": n1, "_n2": n2, "_n12": bc(n12),
        "_v1": bc(v1), "_v2": bc(v2), "_v12": bc(v12),
    }


def sym_outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Symmetrised outer product a^(i b^j), shape (P, 3, 3)."""
    ab = a[..., :, None] * b[..., None, :]
    return 0.5 * (ab + np.swapaxes(ab, -1, -2))


# ── The reference metric: BFP eq. (7.2), even sector, "body 1" half ──────────

def _half(G, mA, yA, vA, mB, yB, vB, x) -> dict:
    """The 1/c coefficients of BFP eq. (7.2) BEFORE the 1 <-> 2 addition.
    Keys: ("g00", k) -> (P,); ("g0i", k) -> (P, 3); ("gij", k) -> (P, 3, 3)."""
    g = geometry(mA, yA, vA, mB, yB, vB, x)
    m1, m2 = g["m1"], g["m2"]
    r1, r2, r12, S = g["r1"], g["r2"], g["r12"], g["S"]
    n1v1, n1v2, n2v1, n2v2 = g["n1v1"], g["n1v2"], g["n2v1"], g["n2v2"]
    n12v1, n12v2, n12v12 = g["n12v1"], g["n12v2"], g["n12v12"]
    v1sq, v2sq, v1v2 = g["v1sq"], g["v2sq"], g["v1v2"]
    n1, n2, n12, v1 = g["_n1"], g["_n2"], g["_n12"], g["_v1"]
    P = r1.shape[0]
    eye = np.broadcast_to(np.eye(3), (P, 3, 3))

    # ---- g_00 + 1 ----------------------------------------------------------
    g00_2 = 2.0 * G * m1 / r1

    g00_4 = (G * m1 / r1 * (-n1v1 ** 2 + 4.0 * v1sq)
             - 2.0 * G ** 2 * m1 ** 2 / r1 ** 2
             + G ** 2 * m1 * m2 * (-2.0 / (r1 * r2)
                                   - r1 / (2.0 * r12 ** 3)
                                   + r1 ** 2 / (2.0 * r2 * r12 ** 3)
                                   - 5.0 / (2.0 * r2 * r12)))

    g00_6 = (
        G * m1 / r1 * (0.75 * n1v1 ** 4 - 3.0 * n1v1 ** 2 * v1sq + 4.0 * v1sq ** 2)
        + G ** 2 * m1 ** 2 / r1 ** 2 * (3.0 * n1v1 ** 2 - v1sq)
        + 2.0 * G ** 3 * m1 ** 3 / r1 ** 3
        + G ** 2 * m1 * m2 * (
            v1sq * (3.0 * r1 ** 3 / (8.0 * r12 ** 5)
                    - 3.0 * r1 ** 2 * r2 / (8.0 * r12 ** 5)
                    - 3.0 * r1 * r2 ** 2 / (8.0 * r12 ** 5)
                    + 3.0 * r2 ** 3 / (8.0 * r12 ** 5)
                    - 37.0 * r1 / (8.0 * r12 ** 3)
                    + r1 ** 2 / (r2 * r12 ** 3)
                    + 3.0 * r2 / (8.0 * r12 ** 3)
                    + 2.0 * r2 ** 2 / (r1 * r12 ** 3)
                    + 6.0 / (r1 * r12) - 5.0 / (r2 * r12)
                    - 8.0 * r12 / (r1 * r2 * S) + 16.0 / (r12 * S))
            + v1v2 * (8.0 / (r1 * r2)
                      - 3.0 * r1 ** 3 / (4.0 * r12 ** 5)
                      + 3.0 * r1 ** 2 * r2 / (4.0 * r12 ** 5)
                      + 13.0 * r1 / (4.0 * r12 ** 3)
                      - 2.0 * r1 ** 2 / (r2 * r12 ** 3)
                      - 6.0 / (r1 * r12) - 16.0 / (r1 * S) - 12.0 / (r12 * S))
            + n12v1 ** 2 * (-15.0 * r1 ** 3 / (8.0 * r12 ** 5)
                            + 15.0 * r1 ** 2 * r2 / (8.0 * r12 ** 5)
                            + 15.0 * r1 * r2 ** 2 / (8.0 * r12 ** 5)
                            - 15.0 * r2 ** 3 / (8.0 * r12 ** 5)
                            + 57.0 * r1 / (8.0 * r12 ** 3)
                            - 3.0 * r1 ** 2 / (4.0 * r2 * r12 ** 3)
                            - 33.0 * r2 / (8.0 * r12 ** 3)
                            + 7.0 / (4.0 * r2 * r12)
                            - 16.0 / S ** 2 - 16.0 / (r12 * S))
            + n12v1 * n12v2 * (15.0 * r1 ** 3 / (4.0 * r12 ** 5)
                               - 15.0 * r1 ** 2 * r2 / (4.0 * r12 ** 5)
                               - 9.0 * r1 / (4.0 * r12 ** 3)
                               + 12.0 / S ** 2 + 12.0 / (r12 * S))
            + n1v1 ** 2 * (2.0 / (r1 * r2) - r1 / (4.0 * r12 ** 3)
                           - 3.0 * r2 ** 2 / (4.0 * r1 * r12 ** 3)
                           + 7.0 / (4.0 * r1 * r12)
                           - 8.0 / S ** 2 - 8.0 / (r1 * S))
            + n1v1 * n1v2 * (r1 / r12 ** 3 + 16.0 / S ** 2 + 16.0 / (r1 * S))
            - n1v2 ** 2 * (8.0 / S ** 2 + 8.0 / (r1 * S))
            + n12v1 * n1v1 * (-3.0 * r1 ** 2 / r12 ** 4
                              + 3.0 * r2 ** 2 / (2.0 * r12 ** 4)
                              + 3.0 / (2.0 * r12 ** 2) + 16.0 / S ** 2)
            + 16.0 * n1v2 * n2v1 / S ** 2
            + n12v2 * n1v1 * (3.0 * r1 ** 2 / r12 ** 4
                              - 3.0 * r2 ** 2 / (2.0 * r12 ** 4)
                              + 13.0 / (2.0 * r12 ** 2) - 40.0 / S ** 2)
            - 12.0 * n1v1 * n2v2 / S ** 2
            + n12v1 * n1v2 * (3.0 * r1 ** 2 / (2.0 * r12 ** 4)
                              + 4.0 / r12 ** 2 + 16.0 / S ** 2)
            + n12v2 * n1v2 * (-3.0 * r1 ** 2 / (2.0 * r12 ** 4)
                              - 3.0 / r12 ** 2 + 16.0 / S ** 2))
        + G ** 3 * m1 ** 2 * m2 * (
            4.0 / r1 ** 3 + 1.0 / (2.0 * r2 ** 3) + 9.0 / (2.0 * r1 ** 2 * r2)
            - r1 ** 3 / (4.0 * r12 ** 6) + 3.0 * r1 ** 4 / (16.0 * r2 * r12 ** 6)
            - r1 ** 2 * r2 / (8.0 * r12 ** 6) + r1 * r2 ** 2 / (4.0 * r12 ** 6)
            - r2 ** 3 / (16.0 * r12 ** 6) + 5.0 * r1 / (4.0 * r12 ** 4)
            - 23.0 * r1 ** 2 / (8.0 * r2 * r12 ** 4) + 43.0 * r2 / (8.0 * r12 ** 4)
            - 5.0 * r2 ** 2 / (2.0 * r1 * r12 ** 4) - 3.0 / r12 ** 3
            + 3.0 * r1 / (r2 * r12 ** 3) + r2 / (r1 * r12 ** 3)
            - 5.0 * r2 ** 2 / (r1 ** 2 * r12 ** 3) + 4.0 * r2 ** 3 / (r1 ** 3 * r12 ** 3)
            + 3.0 / (2.0 * r1 * r12 ** 2) - r1 ** 2 / (4.0 * r2 ** 3 * r12 ** 2)
            + 3.0 / (16.0 * r2 * r12 ** 2) + 15.0 * r2 / (4.0 * r1 ** 2 * r12 ** 2)
            - 4.0 * r2 ** 2 / (r1 ** 3 * r12 ** 2)
            + 5.0 / (r1 ** 2 * r12) + 5.0 / (r1 * r2 * r12)
            - 4.0 * r2 / (r1 ** 3 * r12) - r12 ** 2 / (4.0 * r1 ** 2 * r2 ** 3)))

    # ---- g_0i --------------------------------------------------------------
    g0i_3 = (-4.0 * G * m1 / r1)[:, None] * v1

    c_n1 = (-G ** 2 * m1 ** 2 / r1 ** 2 * n1v1
            + G ** 2 * m1 * m2 / S ** 2 * (-16.0 * n12v1 + 12.0 * n12v2
                                           - 16.0 * n2v1 + 12.0 * n2v2))
    c_n12 = G ** 2 * m1 * m2 * (-6.0 * n12v12 * r1 / r12 ** 3
                                - 4.0 * n1v1 / r12 ** 2
                                + 12.0 * n1v1 / S ** 2
                                - 16.0 * n1v2 / S ** 2
                                + 4.0 * n12v1 / S * (1.0 / S + 1.0 / r12))
    c_v1 = (G * m1 / r1 * (2.0 * n1v1 ** 2 - 4.0 * v1sq)
            + G ** 2 * m1 ** 2 / r1 ** 2
            + G ** 2 * m1 * m2 * (3.0 * r1 / r12 ** 3 - 2.0 * r2 / r12 ** 3)
            + G ** 2 * m1 * m2 * (-r2 ** 2 / (r1 * r12 ** 3) - 3.0 / (r1 * r12)
                                  + 8.0 / (r2 * r12) - 4.0 / (r12 * S)))
    g0i_5 = c_n1[:, None] * n1 + c_n12[:, None] * n12 + c_v1[:, None] * v1

    # ---- g_ij - d_ij -------------------------------------------------------
    gij_2 = (2.0 * G * m1 / r1)[:, None, None] * eye

    iso4 = (-G * m1 / r1 * n1v1 ** 2 + G ** 2 * m1 ** 2 / r1 ** 2
            + G ** 2 * m1 * m2 * (2.0 / (r1 * r2) - r1 / (2.0 * r12 ** 3)
                                  + r1 ** 2 / (2.0 * r2 * r12 ** 3)
                                  - 5.0 / (2.0 * r1 * r12) + 4.0 / (r12 * S)))
    gij_4 = (iso4[:, None, None] * eye
             + (4.0 * G * m1 / r1)[:, None, None] * sym_outer(v1, v1)
             + (G ** 2 * m1 ** 2 / r1 ** 2)[:, None, None] * sym_outer(n1, n1)
             - (4.0 * G ** 2 * m1 * m2 * (1.0 / S ** 2 + 1.0 / (r12 * S))
                )[:, None, None] * sym_outer(n12, n12)
             + (4.0 * G ** 2 * m1 * m2 / S ** 2)[:, None, None]
             * (sym_outer(n1, n2) + 2.0 * sym_outer(n1, n12)))

    return {("g00", 2): g00_2, ("g00", 4): g00_4, ("g00", 6): g00_6,
            ("g0i", 3): g0i_3, ("g0i", 5): g0i_5,
            ("gij", 2): gij_2, ("gij", 4): gij_4}


ORDERS = {"g00": (2, 4, 6), "g0i": (3, 5), "gij": (2, 4)}
PN_ORDER_OF = {("g00", 2): 0, ("g00", 4): 1, ("g00", 6): 2,
               ("g0i", 3): 1, ("g0i", 5): 2,
               ("gij", 2): 1, ("gij", 4): 2}

# HELD-OUT ORDERS. Everything above is graded against the 2PN reference, which
# an ansatz can match by TRANSCRIPTION: a Laurent polynomial in 1/c truncated at
# eps^6 reproduces every coefficient above exactly and is SHORTER than the
# resummation it was truncated from, so the description-length term rewards it.
# The orders below are the answer to that: in the ONE-BODY sector the exact
# solution is boosted harmonic Schwarzschild, which is known at EVERY order, so
# eps^6..eps^10 are ground truth that costs nothing to grade and that no
# truncation can reach. Note this imports no two-body 3PN/4PN knowledge -- it is
# the exact one-body metric, continued past where the PN reference stops.
HELD_OUT_ORDERS = {"g00": (8, 10), "g0i": (7, 9), "gij": (6, 8)}
HELD_OUT_PN_ORDER_OF = {("g00", 8): 3, ("g0i", 7): 3, ("gij", 6): 3,
                        ("g00", 10): 4, ("g0i", 9): 4, ("gij", 8): 4}
# Highest 1/c coefficient any evaluation needs (the g_00 4PN one).
KMAX_HELD_OUT = 10


def reference_coefficients(cfg: dict, x: np.ndarray, G: float = 1.0) -> dict:
    """BFP eq. (7.2) with the 1 <-> 2 image added, as 1/c coefficients."""
    a = _half(G, cfg["m1"], cfg["y1"], cfg["v1"],
              cfg["m2"], cfg["y2"], cfg["v2"], x)
    b = _half(G, cfg["m2"], cfg["y2"], cfg["v2"],
              cfg["m1"], cfg["y1"], cfg["v1"], x)
    return {k: a[k] + b[k] for k in a}


def assemble_metric(coeffs: dict, eps) -> np.ndarray:
    """1/c coefficients -> the full metric g_mu_nu, shape (P, 4, 4). `eps` may
    be complex (the Cauchy circle) or an array broadcasting against (P,)."""
    g00 = sum(coeffs[("g00", k)] * eps ** k for k in ORDERS["g00"]
              if ("g00", k) in coeffs)
    g0i = sum(coeffs[("g0i", k)] * eps ** k for k in ORDERS["g0i"]
              if ("g0i", k) in coeffs)
    gij = sum(coeffs[("gij", k)] * eps ** k for k in ORDERS["gij"]
              if ("gij", k) in coeffs)
    P = np.shape(g00)[0]
    out = np.zeros((P, 4, 4), dtype=np.result_type(g00, gij, np.float64))
    out[:, 0, 0] = -1.0 + g00
    out[:, 0, 1:] = g0i
    out[:, 1:, 0] = g0i
    out[:, 1:, 1:] = np.broadcast_to(np.eye(3), (P, 3, 3)) + gij
    return out


# ── 1/c coefficient extraction from a closed-form expression ─────────────────

def cauchy_coefficients(f, kmax: int, rho: float = 0.35, n: int = 48) -> list:
    """Taylor coefficients a_0..a_kmax of an analytic f(eps) at eps = 0, by the
    Cauchy integral on |eps| = rho.

    Why not finite differences or a real-axis fit: the graded coefficients span
    six orders of magnitude and a real-axis fit loses them to cancellation. The
    contour estimate costs n evaluations for ALL orders at once and its error is
    roundoff/rho^k (~1e-13 at k = 6, rho = 0.35) plus an aliasing term
    a_{k+n} rho^n, utterly negligible for n = 48. rho must stay inside the
    radius of convergence, which is set by the nearest singularity of the ansatz
    (typically eps^2 ~ r/(2Gm), i.e. |eps| ~ 1.2 for the sampled geometry) --
    `ansatz` re-extracts at a second radius and rejects a hypothesis whose two
    estimates disagree, which is how a branch point inside the contour is caught.
    """
    vals = np.stack([np.asarray(f(e), dtype=complex) for e in eps_ring(rho, n)])
    return coefficients_from_ring(vals, kmax, rho)


def eps_ring(rho: float, n: int) -> np.ndarray:
    """The n sample points of the contour |eps| = rho."""
    return rho * np.exp(2j * np.pi * np.arange(n) / n)


def coefficients_from_ring(vals: np.ndarray, kmax: int, rho: float) -> list:
    """Taylor coefficients a_0..a_kmax from values on `eps_ring`, where the ring
    runs along axis 0 of `vals` (any trailing shape is carried through)."""
    n = vals.shape[0]
    j = np.arange(n)
    return [np.tensordot(np.exp(-2j * np.pi * k * j / n) / (n * rho ** k),
                         vals, axes=(0, 0)) for k in range(kmax + 1)]


def split_coefficients(a: list, orders: dict) -> dict:
    """A list of 1/c coefficients (each (P,4,4)) -> the ("g00"/"g0i"/"gij",
    order) layout used everywhere, for the orders asked for."""
    out = {}
    for k in orders.get("g00", ()):
        out[("g00", k)] = a[k][:, 0, 0].real
    for k in orders.get("g0i", ()):
        out[("g0i", k)] = a[k][:, 0, 1:].real
    for k in orders.get("gij", ()):
        out[("gij", k)] = a[k][:, 1:, 1:].real
    return out


def coefficients_from_metric(metric_of_eps, kmax: int, rho: float,
                             n: int, orders: dict | None = None) -> dict:
    """Run `cauchy_coefficients` on a callable eps -> g_mu_nu (P,4,4) and split
    the result into the ("g00"/"g0i"/"gij", order) layout used everywhere."""
    a = cauchy_coefficients(metric_of_eps, kmax, rho, n)
    return split_coefficients(a, ORDERS if orders is None else orders)


def exact_one_body_coefficients(cfg: dict, x: np.ndarray, G: float,
                                rho: float, n: int) -> dict:
    """The HELD-OUT ground truth: the 1/c coefficients of the exact boosted
    harmonic-Schwarzschild metric, at the orders the 2PN reference does not
    reach. Only meaningful on a one-body (test_mass) configuration, where a lone
    unaccelerated body makes that metric exact."""
    ring = eps_ring(rho, n)
    vals = np.stack([boosted_schwarzschild(cfg["m1"], cfg["y1"], cfg["v1"],
                                           x, e, G) for e in ring])
    return split_coefficients(coefficients_from_ring(vals, KMAX_HELD_OUT, rho),
                              HELD_OUT_ORDERS)


# ── Exact one-body solution: boosted harmonic Schwarzschild ──────────────────

def boosted_schwarzschild(m: float, y: np.ndarray, v: np.ndarray,
                          x: np.ndarray, eps, G: float = 1.0) -> np.ndarray:
    """The EXACT metric of a single mass m in uniform motion, in harmonic
    coordinates: Schwarzschild in harmonic form,

        g'_00 = -(1-u)/(1+u),  g'_ij = (1+u)^2 d_ij + u^2 (1+u)/(1-u) n'_i n'_j,
        u = G m / (c^2 r'),   r' = |x' - y'|  (rest-frame separation),

    Lorentz-transformed to the lab frame. Since a lone body is unaccelerated,
    this is the exact solution, and BFP eq. (7.2) at m2 = 0 must be its 1/c
    expansion -- which is test 1 below.
    """
    x = np.atleast_2d(np.asarray(x, float))
    v = np.asarray(v, float)
    P = x.shape[0]
    vsq = float(v @ v)
    gam = 1.0 / np.sqrt(1.0 - vsq * eps ** 2)
    d = x - np.asarray(y, float)                        # (P, 3), lab separation
    if vsq > 0.0:
        vhat = v / np.sqrt(vsq)
        dpar = d @ vhat                                 # (P,)
        dprime = d + ((gam - 1.0) * dpar)[:, None] * vhat
    else:
        dprime = d.astype(complex) if np.iscomplexobj(gam) else d.copy()
    rp = np.sqrt(np.sum(dprime ** 2, axis=-1))          # rest-frame distance
    npr = dprime / rp[:, None]
    u = G * m * eps ** 2 / rp

    dt = np.result_type(np.asarray(u), np.asarray(gam), np.float64)
    gp = np.zeros((P, 4, 4), dtype=dt)
    gp[:, 0, 0] = -(1.0 - u) / (1.0 + u)
    gp[:, 1:, 1:] = ((1.0 + u) ** 2)[:, None, None] * np.eye(3) \
        + (u ** 2 * (1.0 + u) / (1.0 - u))[:, None, None] \
        * npr[:, :, None] * npr[:, None, :]

    # Boost lab -> rest frame: x'^a = L^a_b x^b, with x^0 = c t, so v/c = v eps.
    L = np.zeros((4, 4), dtype=dt)
    L[0, 0] = gam
    L[0, 1:] = -gam * v * eps
    L[1:, 0] = -gam * v * eps
    L[1:, 1:] = np.eye(3)
    if vsq > 0.0:
        vhat = v / np.sqrt(vsq)
        L[1:, 1:] = np.eye(3) + (gam - 1.0) * np.outer(vhat, vhat)
    return np.einsum("am,bn,pab->pmn", L, L, gp)


# ── Harmonic gauge condition ─────────────────────────────────────────────────

def _pn1_half(G, m_self, m_other, r, n, v_self, v_other) -> np.ndarray:
    """The 1PN (EIH) correction to one body's acceleration, in harmonic
    coordinates, as the COEFFICIENT of eps^2: a = a_Newton + eps^2 * this.
    `n` points from the other body to this one."""
    nvs, nvo = float(n @ v_self), float(n @ v_other)
    return (G * m_other / r ** 2) * (
        n * (5.0 * G * m_self / r + 4.0 * G * m_other / r + 1.5 * nvo ** 2
             - float(v_self @ v_self) + 4.0 * float(v_self @ v_other)
             - 2.0 * float(v_other @ v_other))
        + (v_self - v_other) * (4.0 * nvs - 3.0 * nvo))


def state_directions(cfg: dict, G: float) -> tuple[np.ndarray, np.ndarray]:
    """d/dt of the 12-dim state (y1, y2, v1, v2), split by order in eps:

        d(state)/dt = u_newton + eps^2 * u_1pn + O(eps^4).

    The metric is a functional of (y_a, v_a) with accelerations already
    eliminated by the equations of motion, so a time derivative of it is only as
    accurate as the acceleration fed in: an acceleration whose relative error is
    O(eps^n) first disturbs the harmonic-gauge identity at eps^(n+4) for mu = i
    and eps^(n+5) for mu = 0 (measured in the self-test below). With the
    Newtonian acceleration alone (n = 2) that is eps^6 and eps^7, which are
    exactly the orders where the gauge identity would otherwise start saying
    something about the metric; carrying the 1PN (EIH) piece separately moves
    the contamination to eps^8 and eps^9 and costs one extra directional
    derivative rather than an eps-dependent integrator.
    """
    d = cfg["y1"] - cfg["y2"]
    r = float(np.linalg.norm(d))
    n = d / r
    m1, m2, v1, v2 = cfg["m1"], cfg["m2"], cfg["v1"], cfg["v2"]
    newton = np.concatenate([v1, v2,
                             -G * m2 * d / r ** 3, +G * m1 * d / r ** 3])
    pn1 = np.concatenate([np.zeros(6),
                          _pn1_half(G, m1, m2, r, n, v1, v2),
                          _pn1_half(G, m2, m1, r, -n, v2, v1)])
    return newton, pn1


def _shift_state(cfg: dict, u: np.ndarray, t: float) -> dict:
    return {**cfg,
            "y1": cfg["y1"] + t * u[0:3], "y2": cfg["y2"] + t * u[3:6],
            "v1": cfg["v1"] + t * u[6:9], "v2": cfg["v2"] + t * u[9:12]}


_STENCIL = ((-2, 1.0 / 12), (-1, -2.0 / 3), (1, 2.0 / 3), (2, -1.0 / 12))


def _gothic(g: np.ndarray) -> np.ndarray:
    """sqrt(-g) g^{mu nu} for a stack of metrics with trailing shape (4, 4)."""
    det = np.linalg.det(g)
    return np.sqrt(-det)[..., None, None] * np.linalg.inv(g)


def gauge_coefficients(metric_fn, cfg: dict, x: np.ndarray, ring: np.ndarray,
                       G: float = 1.0, kmax: int = 7,
                       h: float = 1e-3) -> list:
    """1/c coefficients of H^mu = d_nu[sqrt(-g) g^{mu nu}] for ANY metric.

    `metric_fn(cfg, x) -> (n, P, 4, 4)` returns the metric at every eps of
    `ring` at once; `ansatz.metric_on_ring` and `reference_metric_fn` both
    provide it. Returns a list of (P, 4) coefficient arrays. Spatial derivatives
    and the state-space time derivative are 5-point central differences on the
    analytic metric; d_0 = eps d_t because x^0 = c t.

    H^mu = 0 is not a gauge one can impose after the fact -- for a metric in
    harmonic coordinates it is part of the field equations, and it involves NO
    reference metric. That is what makes it the one test the 2PN grading cannot
    supply on the two-body frontier: an expression fitted to eps^6 and stopping
    there generically violates it at the next order, while a resummation that
    keeps solving the field equations does not.
    """
    x = np.atleast_2d(np.asarray(x, float))
    eps = np.asarray(ring).reshape(-1, 1, 1)             # against (n, P, 4)
    u_newton, u_pn1 = state_directions(cfg, G)

    def d_state(u):
        """d/dt of the gothic metric along a state-space direction (the
        direction is unit-normalised so the step size is |u|-independent)."""
        mag = float(np.linalg.norm(u))
        hat = u / mag if mag else u                       # mag = 0 -> zero result
        acc = None
        for s, w in _STENCIL:
            term = (mag * w / h) * _gothic(metric_fn(_shift_state(cfg, hat, s * h), x))
            acc = term if acc is None else acc + term
        return acc

    out = eps * (d_state(u_newton)[..., 0]
                 + eps ** 2 * d_state(u_pn1)[..., 0])
    for i in range(3):                                    # d_i
        shift = np.zeros(3)
        shift[i] = 1.0
        for s, w in _STENCIL:
            out = out + (w / h) * _gothic(metric_fn(cfg, x + s * h * shift))[..., i + 1]
    return coefficients_from_ring(out, kmax, float(np.abs(ring[0])))


def reference_metric_fn(G: float, ring: np.ndarray):
    """`metric_fn` for the 2PN reference itself, for validation."""
    def fn(cfg_t, xx):
        coeffs = reference_coefficients(cfg_t, xx, G)
        return np.stack([assemble_metric(coeffs, e) for e in ring])
    return fn


# WHICH ORDERS OF H^mu MEAN WHAT, given `state_directions` (see its docstring
# for the order counting, and self-test 2 for the measurement):
#
#   eps^2..eps^7   a statement about the METRIC, to extraction precision;
#   eps^8, eps^9   contaminated by the missing 2PN equations of motion.
#
# EXACT: for a lone body the metric IS exact (boosted Schwarzschild, and an
# unaccelerated worldline makes even the stepper exact), so every order below
# must vanish -- this is a hard gate.
#
# PARITY. With g_00, g_ij even in eps and g_0i odd, H^0 is odd and H^i even, so
# H^0 at even orders and H^i at odd orders vanish identically and carry no
# information about a parity-respecting ansatz; the content is H^0 at eps^3,
# eps^5, eps^7 and H^i at eps^2, eps^4, eps^6. They are kept in the set anyway,
# because an ansatz is NOT obliged to respect that parity -- a channel with an
# odd power of 1/c in g_00 breaks it, and then those entries stop being zero.
GAUGE_ORDERS_EXACT = tuple((mu, k) for k in range(2, 8) for mu in ("H0", "Hi"))
# FRONTIER: the first orders at which the 2PN reference itself stops solving the
# field equations, because it is a truncation. Nothing known passes them, so
# they are scored against the reference's own violation rather than gated.
GAUGE_ORDERS_FRONTIER = (("Hi", 6), ("H0", 7))

_GAUGE_KMAX = 7


def gauge_component(coeffs: list, key: tuple) -> float:
    """max |H^mu| at one (component, order) key, over the field points."""
    mu, k = key
    block = coeffs[k][:, 0] if mu == "H0" else coeffs[k][:, 1:]
    return float(np.max(np.abs(block)))


def newtonian_scale(cfg: dict, x: np.ndarray, G: float) -> float:
    """|g_00 at eps^2|, the natural unit to measure a gauge residual against."""
    return float(np.max(np.abs(reference_coefficients(cfg, x, G)[("g00", 2)])))


_gauge_floor_cache: dict = {}


def reference_gauge_floor(constants: dict) -> list[dict]:
    """The 2PN reference's OWN violation of the gauge identity at the frontier
    orders, per gauge configuration -- the yardstick an ansatz is measured
    against there. A resummation that keeps solving the field equations past
    eps^6 scores below 1; a 1/c polynomial that stops at eps^6 scores at 1."""
    key = (constants["G"], constants["eps_radius"], constants["eps_samples"],
           constants["r_release"], tuple(constants["mass_ratios"]),
           tuple(constants["separations"]),
           tuple(map(tuple, constants["field_points"])))
    if key not in _gauge_floor_cache:
        G = constants["G"]
        x = field_points(constants)
        ring = eps_ring(constants["eps_radius"], constants["eps_samples"])
        fn = reference_metric_fn(G, ring)
        out = []
        for cfg in gauge_configurations(constants):
            coeffs = gauge_coefficients(fn, cfg, x, ring, G, kmax=_GAUGE_KMAX)
            scale = newtonian_scale(cfg, x, G)
            out.append({k: gauge_component(coeffs, k) / scale
                        for k in GAUGE_ORDERS_FRONTIER})
        _gauge_floor_cache[key] = out
    return _gauge_floor_cache[key]


# ── Self-tests ───────────────────────────────────────────────────────────────

def _rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = max(np.max(np.abs(b)), 1e-30)
    return float(np.max(np.abs(a - b)) / scale)


def _independent_g00_1pn_interaction(cfg, x, G) -> np.ndarray:
    """The 1PN interaction part of g_00 at eps^4, re-derived independently of
    eq. (7.2) from the standard 1PN potential

        g_00 = -1 + 2V/c^2 - 2V^2/c^4,
        V = sum_a G ma~/ra + (1/2) d_t^2 sum_a G m_a r_a,
        ma~ = m_a [1 + (3 v_a^2/2 - G m_b/r_ab)/c^2],

    keeping only the m1*m2 pieces (the self terms are covered by test 1):
      -2V^2/c^4  ->  -4 G^2 m1 m2/(r1 r2)
      ma~        ->  -2 G^2 m_a m_b/(r_a r_ab)
      d_t^2 r_a  ->  -G m_a n_a.a_a = +G^2 m_a m_b (n_a.n_ab)/r_ab^2
    with (n1.n12) = (r2^2 - r1^2 - r12^2)/(2 r1 r12)."""
    g = geometry(cfg["m1"], cfg["y1"], cfg["v1"],
                 cfg["m2"], cfg["y2"], cfg["v2"], x)
    m1, m2, r1, r2, r12 = g["m1"], g["m2"], g["r1"], g["r2"], g["r12"]
    return G ** 2 * m1 * m2 * (
        -4.0 / (r1 * r2)
        - 2.0 / (r1 * r12) - 2.0 / (r2 * r12)
        + (r2 ** 2 - r1 ** 2 - r12 ** 2) / (2.0 * r1 * r12 ** 3)
        + (r1 ** 2 - r2 ** 2 - r12 ** 2) / (2.0 * r2 * r12 ** 3))


if __name__ == "__main__":
    C = DEFAULT_CONSTANTS
    G = C["G"]
    X = field_points(C)
    results: dict[str, bool] = {}

    # 0) The sample is inside the near zone and away from both worldlines --
    #    the HELD-OUT sample too, which has its own field points and its own
    #    separations and so cannot inherit this from the graded one.
    def _closest(pts, cfgs):
        return min(min(np.min(np.linalg.norm(pts - c["y1"], axis=-1)),
                       np.min(np.linalg.norm(pts - c["y2"], axis=-1)))
                   for c in cfgs)

    dmin = _closest(X, configurations(C))
    hmin = _closest(heldout_field_points(C), heldout_configurations(C))
    print(f"[test 0] closest field point to a body: {dmin:.2f} M graded, "
          f"{hmin:.2f} M held out (need >= {MIN_FIELD_DISTANCE})")
    results["field points are outside the bodies"] = (
        min(dmin, hmin) >= MIN_FIELD_DISTANCE)

    # 1) One-body limit vs the EXACT boosted harmonic Schwarzschild metric.
    #    Validates every self term of eq. (7.2) -- O(G), O(G^2), O(G^3), in all
    #    three components -- at 1PN and at 2PN.
    print("\n[test 1] m2 = 0 vs exact boosted harmonic Schwarzschild")
    worst = 0.0
    for cfg in configurations(C):
        if not cfg["test_mass"]:
            continue
        ref = reference_coefficients(cfg, X, G)
        exact = coefficients_from_metric(
            lambda e: boosted_schwarzschild(cfg["m1"], cfg["y1"], cfg["v1"],
                                            X, e, G),
            max(6, 0), C["eps_radius"], C["eps_samples"])
        for key in sorted(ref, key=str):
            err = _rel(ref[key], exact[key])
            worst = max(worst, err)
            print(f"           r12={cfg['r12']:5.1f}  {key[0]}[eps^{key[1]}]  "
                  f"rel err = {err:.2e}")
    results["one-body sector == boosted Schwarzschild"] = worst < 1e-9
    print(f"           worst = {worst:.2e}")

    # 2) Harmonic gauge condition, order by order in eps, AND the order counting
    #    that says which orders of it mean anything. The reference is a 2PN
    #    truncation, so it must satisfy the identity up to the point where its
    #    own truncation bites -- H^i at eps^6 and H^0 at eps^7 -- and no further.
    #    Running it a second time with the 1PN acceleration switched off shows
    #    where the WORLDLINE accuracy enters instead of the metric: an
    #    acceleration error of relative order eps^2 must leave eps^2..eps^5
    #    untouched and move eps^6/eps^7. That is what licenses the frontier
    #    orders in GAUGE_ORDERS_FRONTIER as statements about the metric.
    print("\n[test 2] harmonic gauge condition d_nu[sqrt(-g) g^{mu nu}] = 0")
    cfg = head_on_config(C, 3.0, 9.0)
    ring = eps_ring(C["eps_radius"], C["eps_samples"])
    scale = newtonian_scale(cfg, X, G)
    coef = gauge_coefficients(reference_metric_fn(G, ring), cfg, X, ring, G,
                              kmax=_GAUGE_KMAX)
    _full = state_directions
    globals()["state_directions"] = lambda c_, g_: (_full(c_, g_)[0],
                                                    np.zeros(12))
    try:
        newt = gauge_coefficients(reference_metric_fn(G, ring), cfg, X, ring, G,
                                  kmax=_GAUGE_KMAX)
    finally:
        globals()["state_directions"] = _full

    # H^0 is odd in eps and H^i even (see GAUGE_ORDERS_EXACT), so half of these
    # are zero by parity alone; the ones that carry content are H^0 at eps^3,
    # eps^5 and H^i at eps^2, eps^4.
    vanishes = {("H0", k) for k in range(2, 7)} | {("Hi", k) for k in range(2, 6)}
    gauge_ok = True
    for k in range(2, _GAUGE_KMAX + 1):
        for mu in ("H0", "Hi"):
            val = gauge_component(coef, (mu, k)) / scale
            no_pn1 = gauge_component(newt, (mu, k)) / scale
            if (mu, k) in vanishes:                 # must vanish for BOTH
                ok = val < 1e-6 and no_pn1 < 1e-6
                note = "<- must vanish"
            elif (mu, k) in GAUGE_ORDERS_FRONTIER:  # the reference's own floor
                ok = val > 1e-6 and abs(val - no_pn1) > 0.1 * val
                note = "<- frontier: nonzero, and moved by the 1PN worldline"
            else:
                ok, note = True, ""
            gauge_ok &= ok
            print(f"           {mu}[eps^{k}] = {val:.2e}  "
                  f"(Newtonian worldline: {no_pn1:.2e})  {note}"
                  f"{'' if ok else '   FAIL'}")
    results["gauge identity vanishes where the metric is exact"] = gauge_ok

    # 2b) The HELD-OUT ground truth, against a closed form with coefficients
    #     known by hand. Schwarzschild in harmonic form at rest has
    #     g_00 = -(1-u)/(1+u) = -1 + 2u - 2u^2 + ..., u = G m/(c^2 r), so the
    #     eps^(2k) coefficient of g_00 is exactly 2 (-1)^(k+1) (G m/r)^k. This
    #     checks the eps^6..eps^10 extraction that `one_body_3pn`/`one_body_4pn`
    #     are graded on, without going through boosted_schwarzschild at all.
    print("\n[test 2b] held-out orders vs the harmonic Schwarzschild series")
    m, y0 = 0.8, np.zeros(3)
    at_rest = {"m1": m, "y1": y0, "v1": np.zeros(3),
               "m2": 0.0, "y2": np.array([0.0, 0.0, 9.0]), "v2": np.zeros(3),
               "test_mass": True}
    got = exact_one_body_coefficients(at_rest, X, G, C["eps_radius"],
                                      C["eps_samples"])
    u1 = G * m / np.linalg.norm(X - y0, axis=-1)
    worst = 0.0
    for k in HELD_OUT_ORDERS["g00"]:
        want = 2.0 * (-1.0) ** (k // 2 + 1) * u1 ** (k // 2)
        err = _rel(got[("g00", k)], want)
        worst = max(worst, err)
        print(f"           g00[eps^{k}] vs 2(-1)^{k // 2 + 1}(Gm/r)^{k // 2}"
              f"   rel err = {err:.2e}")
    results["held-out orders extract correctly"] = worst < 1e-7
    print(f"           worst = {worst:.2e}  (gate tolerance {C['tol_heldout']})")

    # 3) Independent re-derivation of the 1PN g_00 interaction terms.
    print("\n[test 3] 1PN g_00 interaction terms vs independent V-potential "
          "derivation")
    worst = 0.0
    for cfg in configurations(C):
        if cfg["test_mass"]:
            continue
        full = reference_coefficients(cfg, X, G)[("g00", 4)]
        # self part of body 1 (m2 = 0) + self part of body 2 (m1 = 0)
        self1 = _half(G, cfg["m1"], cfg["y1"], cfg["v1"],
                      0.0, cfg["y2"], cfg["v2"], X)[("g00", 4)]
        self2 = _half(G, cfg["m2"], cfg["y2"], cfg["v2"],
                      0.0, cfg["y1"], cfg["v1"], X)[("g00", 4)]
        worst = max(worst, _rel(full - self1 - self2,
                                _independent_g00_1pn_interaction(cfg, X, G)))
    print(f"           worst rel err = {worst:.2e}")
    results["1PN g_00 interaction == independent derivation"] = worst < 1e-12

    # 4) Large-|x| exponents. Individual terms of eq. (7.2) grow as fast as
    #    |x|^3 (e.g. 3 r1^4/(16 r2 r12^6) in the G^3 m1^2 m2 block) and only
    #    their SUM has the exponent below -- so each expected value encodes
    #    several independent cancellations spanning the whole block. This is
    #    the one handle on the eps^6 INTERACTION terms, which test 2 cannot
    #    reach: a single mistyped coefficient there would almost certainly
    #    leave an |x|^3 or |x|^2 residue and show up as an exponent of 3 or 2.
    #    (Growth is physical: the near-zone expansion of the retarded potentials
    #    generates r * d_t^2(...) terms that need not vanish at 2PN.)
    print("\n[test 4] large-|x| exponents (near-zone cancellations)")
    cfg = head_on_config(C, 3.0, 9.0)
    R = np.array([1e3, 2e3, 4e3, 8e3])
    direction = np.array([3.0, 4.0, 12.0]) / 13.0
    far = R[:, None] * direction
    ref = reference_coefficients(cfg, far, G)
    expected = {("g00", 4): -1.0, ("g00", 6): +1.0,
                ("g0i", 5): 0.0, ("gij", 4): -1.0}
    growth_ok = True
    for key, want in expected.items():
        vals = np.abs(ref[key]).reshape(len(R), -1).max(axis=1)
        slope = float(np.mean(np.diff(np.log(vals)) / np.diff(np.log(R))))
        ok = abs(slope - want) < 0.05
        growth_ok &= ok
        print(f"           {key[0]}[eps^{key[1]}] ~ |x|^{slope:+.3f} "
              f"(expect {want:+.0f}){'' if ok else '   FAIL'}")
    results["large-|x| cancellations hold"] = growth_ok

    # 5) The extractor itself, against a closed form with KNOWN coefficients.
    def known(e):
        g = np.zeros((1, 4, 4), dtype=complex)
        g[0, 0, 0] = 1.0 / (1.0 - 0.4 * e ** 2)         # 1 + .4 e^2 + .16 e^4 ..
        g[0, 0, 1] = g[0, 1, 0] = 0.3 * e ** 3
        return g

    print("\n[test 5] Cauchy extractor against a known series")
    a = cauchy_coefficients(known, 6, C["eps_radius"], C["eps_samples"])
    errs = [abs(a[k][0, 0, 0].real - 0.4 ** (k // 2)) for k in (0, 2, 4, 6)]
    errs.append(abs(a[3][0, 0, 1].real - 0.3))
    print(f"           max err on known coefficients = {max(errs):.2e}")
    results["extractor recovers a known series"] = max(errs) < 1e-12

    print("\n" + "-" * 68)
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("\nNOTE: the O(G^2 m1 m2) and O(G^3 m1^2 m2) block of g_00 at eps^6 is\n"
          "      the ONLY part of eq. (7.2) not covered above -- the eps^7 gauge\n"
          "      identity that would close it needs g_0i at eps^7, which BFP\n"
          "      does not give.")
    raise SystemExit(0 if all(results.values()) else 1)
