"""
The hypothesis space: CLOSED-FORM metric ansaetze, and the deterministic grading
of their 1/c expansion against the known 1PN and 2PN metric.

A hypothesis is not a list of PN coefficients -- it is a closed-form expression
for the metric of the head-on binary, of the kind one writes down as a
resummation (superposed boosted Schwarzschild, Kerr-Schild superpositions,
conformally-flat punctures, matched near-zone forms). The evaluator Taylor-
expands it in eps = 1/c and asks whether the coefficients ARE the known ones.

THE DECOMPOSITION. The metric of a head-on pair is written as flat space plus a
"body 1" half plus its 1 <-> 2 image (the same assembly as the reference; see
reference._half), each half expanded on a fixed basis of spatial vectors and
symmetric tensors built from the geometry:

    g_00 = -1  + [g00]                                     + (1 <-> 2)
    g_0i =       sum_V [V_*] * V^i                         + (1 <-> 2)
    g_ij = d_ij + [giso] d_ij + sum_T [T_*] * T^(ij)       + (1 <-> 2)

The bracketed CHANNELS are what a hypothesis proposes: each is a closed-form
scalar expression in the alphabet SCALARS (which includes c, so the ansatz is a
resummation, not an order-by-order table). The 1 <-> 2 image is added by the
evaluator, so the relabelling symmetry every binary metric must have is
structural and cannot be got wrong. A channel left out is identically zero.

The basis is complete for this problem in the sense that matters: the exact
one-body solution (boosted harmonic Schwarzschild) and every term of the
reference metric fall inside it -- test 1 below writes the former as a DSL spec
and checks it passes the one-body gates to 1e-10.

EXTRACTION. Each channel is compiled to a numpy callable and the whole metric is
evaluated on the Cauchy contour |eps| = rho, from which every 1/c coefficient
comes out at once (reference.cauchy_coefficients explains why a contour rather
than finite differences). The extraction is repeated on a second, smaller
contour: an ansatz with a singularity or a branch cut inside the contour gives
two different answers, and is rejected (`radius_ok`) rather than silently
graded on a wrong series.

GATES. `newtonian` (eps^2 of g_00), then the ANCHOR -- `one_body_1pn` and
`one_body_2pn`, graded on the m2 = 0 configurations where the exact answer is
boosted Schwarzschild -- and then the FRONTIER: `pn1_g00/g0i/gij` and
`pn2_g00/g0i/gij` on the true two-body configurations, where everything the
anchor cannot see is the O(G^2 m1 m2) and O(G^3 m1^2 m2) interaction structure.
An ansatz that gets the self sector right and the interaction sector wrong
passes the first three and fails the rest, which is exactly the intended split:
the one-body sector is known in closed form, the resummed interaction sector is
what a new analytical expression would have to supply.

ANTI-TRANSCRIPTION. Everything above can be passed WITHOUT resumming anything:
type the known PN metric in as a polynomial in 1/c, stop at eps^6, and every
graded coefficient is exact -- in less DSL than the resummation it was truncated
from, so the description-length term actively prefers the fake (self-test 6
measures both). Two gates exist to refuse it, and neither can be satisfied by a
truncated series:

  `one_body_3pn`, `one_body_4pn` -- HELD-OUT orders. The exact one-body metric
    is known at EVERY order, so eps^6..eps^10 are graded against it (see
    reference.HELD_OUT_ORDERS). This adds no PN knowledge: it is the same
    closed form, continued past where the 2PN reference stops. A truncation has
    zero there and scores exactly 1.0.
  `gauge_one_body` -- the FIELD EQUATIONS. H^mu = d_nu[sqrt(-g) g^{mu nu}] is
    computed from the ansatz alone and must vanish order by order; the exact
    solution gives ~1e-11, a truncation ~1e-4.

Both of those are computed at m2 = 0, however, where every interaction term --
being proportional to m1 m2 -- vanishes identically. They protect the ANCHOR,
which is recall either way, and say nothing whatever about the two-body
frontier, which is the sector a new expression would have to supply. Typing eq.
(7.2)'s interaction blocks in verbatim passes every one of them. One gate
protects the frontier:

  `gauge_frontier` -- the same field-equation residual on the TWO-BODY
    configurations, at the first orders the truncated 2PN reference itself
    fails (H^i at eps^6, H^0 at eps^7), divided by the reference's own violation
    there. 1.0 means "violates the field equations as much as the truncated PN
    metric does"; eq. (7.2)'s interaction blocks typed in on top of the exact
    anchor measure 3.24 (self-test 7); below `tol_frontier` means the closed
    form is still a solution past the orders it was graded on. It is gated only
    above FRONTIER_PRECONDITION, without which an empty metric collects it for
    free. Nothing known passes it,
    and it is the only number here not measured against a copied answer -- which
    is why, alone among the gauge residuals, it also carries a small capped
    SCORE term (`frontier_weight`, see frontier_excess): as a binary that
    nothing passes it ranked nothing at all, and the search deleted the
    structure that improved it to save 9 DSL nodes (self-test 10).

THE SCORE (lower is better) is LEXICOGRAPHIC IN PN ORDER, not a weighted sum:

    newtonian open  ->  3*_TIER + newtonian residual
    1PN open        ->  2*_TIER + 1PN residual   (ORDER_1PN_GATES)
    2PN open        ->  1*_TIER + 2PN residual   (ORDER_2PN_GATES)
    else            ->  0
    (+ the anti-transcription block at EVERY tier: the held-out orders, the
     off-grid excess, the frontier excess, and 2e-4 * description length as a
     tiebreak)

An order is closed only when its m2 = 0 anchor gate AND its three two-body
coefficient gates are closed, so the interaction sector cannot be skipped.

The tiering is a correctness fix, not a preference. Under a weighted sum the
anchor gates and the interaction gates trade against each other: in one campaign
the hypothesis with pn1_g00 = 0.186 ranked BELOW one with 0.417 because the
latter held two more m2 = 0 anchor gates, so the only hypothesis moving the
interaction sector was never chosen as a parent (self-test 9). Merely
switching the 2PN residual ON when 1PN closes is itself a penalty for closing
it, so the offsets have to be lexicographic rather than additive.

`gauge_one_body` is NOT in the score: it reads only the ansatz and never a
target, so it leads the ranking key instead -- see
headon.problem.HeadOnMetricProblem.integrity_gates. `gauge_frontier` reads only
the ansatz too, but it is the only measure of the sector the whole problem is
about, and a step function nothing passes ranks nothing; it sits in the score as
a capped gradient instead (frontier_excess), and left integrity_gates so as not
to be counted twice.

Run the self-test:  python -m modular_MAS.headon.ansatz
"""

from __future__ import annotations

import numpy as np
import sympy
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

from .reference import (
    GAUGE_ORDERS_EXACT,
    GAUGE_ORDERS_FRONTIER,
    HELD_OUT_ORDERS,
    HELD_OUT_PN_ORDER_OF,
    KMAX_HELD_OUT,
    ORDERS,
    PN_ORDER_OF,
    coefficients_from_ring,
    configurations,
    eps_ring,
    exact_one_body_coefficients,
    field_points,
    gauge_coefficients,
    gauge_component,
    gauge_configurations,
    geometry,
    heldout_configurations,
    heldout_field_points,
    newtonian_scale,
    reference_coefficients,
    reference_gauge_floor,
    split_coefficients,
    sym_outer,
)

# ── The DSL alphabet ─────────────────────────────────────────────────────────

SCALARS: tuple[str, ...] = (
    "G", "c", "m1", "m2",
    "r1", "r2", "r12", "S",
    "n1v1", "n1v2", "n2v1", "n2v2", "n1v12", "n2v12",
    "n12v1", "n12v2", "n12v12",
    "v1sq", "v2sq", "v1v2", "v12sq",
    "n1n2", "n1n12", "n2n12",
)

SCALAR_MEANING = {
    "G": "Newton's constant", "c": "the speed of light -- the expansion is in 1/c",
    "m1": "mass of body 1 (the half being written)", "m2": "mass of body 2",
    "r1": "|x - y1|, field point to body 1", "r2": "|x - y2|",
    "r12": "|y1 - y2|, the separation",
    "S": "r1 + r2 + r12, the two-body interaction variable of the nonlinear "
         "Poisson integrals -- every genuine O(G^2 m1 m2) structure in the "
         "known metric is built from it",
    "n1v1": "n1.v1", "n1v2": "n1.v2", "n2v1": "n2.v1", "n2v2": "n2.v2",
    "n1v12": "n1.(v1-v2)", "n2v12": "n2.(v1-v2)",
    "n12v1": "n12.v1", "n12v2": "n12.v2", "n12v12": "n12.(v1-v2)",
    "v1sq": "v1.v1", "v2sq": "v2.v2", "v1v2": "v1.v2", "v12sq": "(v1-v2)^2",
    "n1n2": "n1.n2", "n1n12": "n1.n12", "n2n12": "n2.n12",
}

FUNCTIONS = {"sqrt": sympy.sqrt, "exp": sympy.exp, "log": sympy.log}

# Channel -> the basis object it multiplies (keys of reference.geometry).
VECTOR_CHANNELS = {"V_v1": "_v1", "V_v2": "_v2", "V_v12": "_v12",
                   "V_n1": "_n1", "V_n2": "_n2", "V_n12": "_n12"}
TENSOR_CHANNELS = {
    "T_n1n1": ("_n1", "_n1"), "T_n2n2": ("_n2", "_n2"),
    "T_n12n12": ("_n12", "_n12"), "T_v1v1": ("_v1", "_v1"),
    "T_v2v2": ("_v2", "_v2"), "T_v12v12": ("_v12", "_v12"),
    "T_n1n2": ("_n1", "_n2"), "T_n1n12": ("_n1", "_n12"),
    "T_n2n12": ("_n2", "_n12"), "T_n1v1": ("_n1", "_v1"),
    "T_n2v2": ("_n2", "_v2"), "T_n12v12": ("_n12", "_v12"),
}
CHANNELS: tuple[str, ...] = ("g00", "giso", *VECTOR_CHANNELS, *TENSOR_CHANNELS)

CHANNEL_MEANING = {
    "g00": "added to g_00 (on top of the flat -1)",
    "giso": "the isotropic part of g_ij: multiplies delta_ij",
}
CHANNEL_MEANING.update(
    {name: f"the {basis.lstrip('_')}^i component of g_0i"
     for name, basis in VECTOR_CHANNELS.items()})
CHANNEL_MEANING.update(
    {name: f"multiplies the symmetrised {a.lstrip('_')}^(i {b.lstrip('_')}^j) "
           "tensor in g_ij" for name, (a, b) in TENSOR_CHANNELS.items()})

MAX_OPS_PER_CHANNEL = 400
MAX_OPS_TOTAL = 2500

_SYMBOLS = {name: sympy.Symbol(name, real=True) for name in SCALARS}
_LOCAL = {**_SYMBOLS, **FUNCTIONS}
# The parser's namespace is the alphabet plus the constructors sympy's own
# tokenizer emits (auto_number -> Integer/Float, auto_symbol -> Symbol/Function)
# and nothing else, so a name the DSL does not define cannot resolve to code.
_GLOBAL = {"Integer": sympy.Integer, "Float": sympy.Float,
           "Rational": sympy.Rational, "Symbol": sympy.Symbol,
           "Function": sympy.Function, **FUNCTIONS}


# ── DSL parsing ──────────────────────────────────────────────────────────────

def parse_channel(text: str) -> sympy.Expr:
    """Parse one channel expression. Raises ValueError with a message the
    evolution agent can act on."""
    text = str(text or "").strip()
    if not text:
        raise ValueError("empty expression")
    try:
        expr = parse_expr(text, local_dict=_LOCAL, global_dict=dict(_GLOBAL),
                          transformations=standard_transformations)
    except Exception as exc:
        raise ValueError(f"cannot parse ({type(exc).__name__}: {exc})") from None
    unknown = sorted(str(s) for s in expr.free_symbols if str(s) not in SCALARS)
    if unknown:
        raise ValueError(f"unknown symbols {unknown}; the alphabet is {list(SCALARS)}")
    applied = expr.atoms(sympy.core.function.AppliedUndef)
    if applied:
        raise ValueError(f"unknown functions {sorted(str(f.func) for f in applied)}; "
                         f"allowed: {sorted(FUNCTIONS)}")
    ops = sympy.count_ops(expr)
    if ops > MAX_OPS_PER_CHANNEL:
        raise ValueError(f"expression too long ({ops} > {MAX_OPS_PER_CHANNEL} nodes)")
    return expr


def channel_syntax_ok(text: str) -> bool:
    """Does this text parse AT ALL? Syntax only -- no alphabet, function or size
    check. `parse_channel_block` uses it to find where a wrapped expression ends,
    and there the two failures must not be confused: an INCOMPLETE line has to
    pull in the next one, while a complete expression that is merely
    inadmissible (unknown symbol, over the node cap) must be kept whole so
    clamp_spec reports the real reason instead of silently keeping some shorter
    prefix of the physics that happens to parse."""
    try:
        parse_expr(str(text or "").strip(), local_dict=_LOCAL,
                   global_dict=dict(_GLOBAL),
                   transformations=standard_transformations)
    except Exception:
        return False
    return True


def clamp_spec(raw: dict) -> tuple[dict, dict]:
    """Keep the channels that parse, drop the rest (clamp philosophy: a wild
    edit degrades instead of crashing). Returns (spec, dropped)."""
    spec, dropped = {}, {}
    for name, text in (raw or {}).items():
        if name not in CHANNELS:
            dropped[str(name)] = f"unknown channel; the catalog is {list(CHANNELS)}"
            continue
        try:
            parse_channel(text)
        except ValueError as exc:
            dropped[name] = str(exc)
            continue
        spec[name] = str(text).strip()
    return spec, dropped


def spec_ops(spec: dict) -> int:
    """Total DSL node count -- the description length the score penalises."""
    total = 0
    for text in (spec or {}).values():
        try:
            total += int(sympy.count_ops(parse_channel(text)))
        except ValueError:
            continue
    return total


def compile_spec(spec: dict):
    """Channel name -> numpy callable of the SCALARS, in order."""
    out = {}
    for name, text in (spec or {}).items():
        if name not in CHANNELS:
            continue
        out[name] = sympy.lambdify(SCALARS, parse_channel(text), modules="numpy")
    return out


# ── Evaluating an ansatz on the Cauchy contour ───────────────────────────────

def _half_on_ring(compiled: dict, geom: dict, G: float,
                  ring: np.ndarray) -> tuple:
    """One 1 <-> 2 half of the ansatz, evaluated for every eps on the contour.
    Returns (g00, g0i, gij) of shapes (n, P), (n, P, 3), (n, P, 3, 3)."""
    n, P = ring.shape[0], geom["r1"].shape[0]
    env = {name: np.asarray(geom[name], float).reshape(1, -1)
           if np.ndim(geom[name]) else float(geom[name])
           for name in SCALARS if name in geom}
    env["G"] = G
    env["c"] = (1.0 / ring).reshape(-1, 1)

    def value(name):
        if name not in compiled:
            return None
        v = compiled[name](*[env[s] for s in SCALARS])
        return np.broadcast_to(np.asarray(v, dtype=complex), (n, P))

    g00 = value("g00")
    g00 = np.zeros((n, P), complex) if g00 is None else g00
    giso = value("giso")
    g0i = np.zeros((n, P, 3), complex)
    for name, basis in VECTOR_CHANNELS.items():
        v = value(name)
        if v is not None:
            g0i = g0i + v[..., None] * geom[basis]
    gij = np.zeros((n, P, 3, 3), complex)
    if giso is not None:
        gij = gij + giso[..., None, None] * np.eye(3)
    for name, (a, b) in TENSOR_CHANNELS.items():
        v = value(name)
        if v is not None:
            gij = gij + v[..., None, None] * sym_outer(geom[a], geom[b])
    return g00, g0i, gij


def metric_on_ring(compiled: dict, cfg: dict, x: np.ndarray, G: float,
                   ring: np.ndarray) -> np.ndarray:
    """The full ansatz metric g_mu_nu on the contour, shape (n, P, 4, 4)."""
    ga = geometry(cfg["m1"], cfg["y1"], cfg["v1"],
                  cfg["m2"], cfg["y2"], cfg["v2"], x)
    gb = geometry(cfg["m2"], cfg["y2"], cfg["v2"],
                  cfg["m1"], cfg["y1"], cfg["v1"], x)
    g00 = g0i = gij = None
    for geom in (ga, gb):
        a, b, cc = _half_on_ring(compiled, geom, G, ring)
        g00 = a if g00 is None else g00 + a
        g0i = b if g0i is None else g0i + b
        gij = cc if gij is None else gij + cc
    n, P = ring.shape[0], x.shape[0]
    out = np.zeros((n, P, 4, 4), complex)
    out[..., 0, 0] = -1.0 + g00
    out[..., 0, 1:] = g0i
    out[..., 1:, 0] = g0i
    out[..., 1:, 1:] = np.eye(3) + gij
    return out


def ansatz_coefficients(compiled: dict, cfg: dict, x: np.ndarray, G: float,
                        rho: float, n: int, kmax: int = KMAX_HELD_OUT) -> list:
    """Full 1/c coefficients a_0..a_kmax of the ansatz metric, each (P, 4, 4).

    kmax runs past the graded 2PN orders on purpose: eps^6..eps^10 are the
    HELD-OUT sector (reference.HELD_OUT_ORDERS), and they come out of the same
    contour for free."""
    vals = metric_on_ring(compiled, cfg, x, G, eps_ring(rho, n))
    return coefficients_from_ring(vals, kmax, rho)


def _graded(a: list) -> dict:
    """Pull the graded (component, order) coefficients out of a full list."""
    return split_coefficients(a, ORDERS)


def _held_out(a: list) -> dict:
    """The same, for the orders above the 2PN reference."""
    return split_coefficients(a, HELD_OUT_ORDERS)


# ── Grading ──────────────────────────────────────────────────────────────────

# gate -> (which configurations, which (component, order) keys)
GATES: dict[str, tuple[str, tuple]] = {
    "newtonian": ("two_body", (("g00", 2),)),
    "one_body_1pn": ("one_body", tuple(k for k, o in PN_ORDER_OF.items() if o == 1)),
    "one_body_2pn": ("one_body", tuple(k for k, o in PN_ORDER_OF.items() if o == 2)),
    # HELD OUT: graded against the EXACT one-body metric, not against the 2PN
    # reference, at orders the reference does not reach. A 1/c polynomial that
    # reproduces every graded coefficient by transcription scores exactly 1.0
    # here, because its coefficients above eps^6 are zero.
    "one_body_3pn": ("one_body",
                     tuple(k for k, o in HELD_OUT_PN_ORDER_OF.items() if o == 3)),
    "one_body_4pn": ("one_body",
                     tuple(k for k, o in HELD_OUT_PN_ORDER_OF.items() if o == 4)),
    "pn1_g00": ("two_body", (("g00", 4),)),
    "pn1_g0i": ("two_body", (("g0i", 3),)),
    "pn1_gij": ("two_body", (("gij", 2),)),
    "pn2_g00": ("two_body", (("g00", 6),)),
    "pn2_g0i": ("two_body", (("g0i", 5),)),
    "pn2_gij": ("two_body", (("gij", 4),)),
}

# Computed from the ansatz alone (no reference enters), so they are listed apart
# from the coefficient gates -- see `_gauge_residuals`.
GAUGE_GATE = "gauge_one_body"
FRONTIER_GATE = "gauge_frontier"

# Same graded coefficients, on configurations and field points that appear in no
# prompt (reference.heldout_configurations). Every OTHER coefficient gate is
# measured on the grid the task text prints, which is 36 numbers per coefficient
# -- few enough that an expression carrying enough free structure can be fitted
# to them. This one asks whether the closed form still holds off that grid.
#
# It reports a GAP, not an accuracy: per coefficient, the held-out residual
# divided by the graded one (floored at that coefficient's gate tolerance, so a
# converged sector divides by the tolerance rather than by zero). A sector the
# ansatz gets wrong everywhere sits at ~1 and says nothing; a sector it gets
# exactly right on the grid and wrong off it blows up. Absolute accuracy is
# already what the coefficient gates measure -- duplicating it here would make
# this gate unpassable until the whole problem is solved, and it would catch no
# fits on the way.
HELDOUT_GATE = "generalises"

# ...and it is awarded only to an ansatz that has closed at least one
# INTERACTION coefficient, since "I overfitted nothing" is true of the empty
# metric too, and a free gate for emptiness is exactly the inversion the
# frontier precondition exists to prevent.
HELDOUT_PRECONDITION: tuple[str, ...] = ("pn1_g00", "pn2_g00", "pn2_g0i",
                                         "pn2_gij")

# `gauge_frontier` is an ABSOLUTE |H^mu| divided by a FIXED yardstick (the
# reference's own violation), with nothing in it that refers to how much
# structure the ansatz contains -- so a metric with almost nothing in it has a
# tiny H^mu and scores near zero for free (measured: near-flat 0.000, Newtonian
# term alone 2.125, the EXACT one-body anchor 4.754). These three gates are what
# make the number a statement about structure rather than about emptiness:
# `newtonian` excludes the empty metric, `gauge_one_body` excludes a one-body
# sector written as a 1/c polynomial (whose own H^mu junk would swamp the
# two-body reading), and `one_body_1pn` requires real velocity structure.
FRONTIER_PRECONDITION: tuple[str, ...] = ("newtonian", "one_body_1pn", GAUGE_GATE)


def frontier_excess(reported: float | None, constants: dict) -> float:
    """`gauge_frontier` as a score term in [0, 1]: 1.0 = no interaction
    structure at all, 0.0 = at the gate.

    THE DIRECTION IS THE WHOLE DESIGN. H^mu is an ABSOLUTE residual, so the
    empty metric's 0.000 is the BEST value on the raw scale, not the worst --
    capping a term built on it would just cap how much emptiness collects. What
    refuses emptiness is charging the MAXIMUM when the reading has not been
    earned (`reported is None`, i.e. FRONTIER_PRECONDITION open): an
    uninterpretable quantity must never be cheaper than a measured bad one.
    Above the precondition the direction is honest by construction, because the
    baseline there is the bare exact anchor -- the WORST value in the pool
    (4.754, measured) -- and only genuine interaction structure lowers it.

    Normalised by that anchor rather than by an arbitrary scale, so the term
    reads as "the fraction of the anchor's own field-equation violation this
    ansatz has not resummed away"."""
    if reported is None:
        return 1.0
    tol = constants["tol_frontier"]
    span = max(constants["frontier_anchor"] - tol, 1e-12)
    return min(max(reported - tol, 0.0) / span, 1.0)

GATE_NAMES: tuple[str, ...] = (*GATES, HELDOUT_GATE, GAUGE_GATE, FRONTIER_GATE)

# THE LADDER the score is lexicographic in. An order is closed when its anchor
# (m2 = 0) gate AND all three of its two-body coefficient gates are closed, so
# the interaction sector cannot be skipped by holding the anchor alone.
# `newtonian` is order 0 and stands alone.
#
# The held-out orders, `generalises`, `gauge_one_body` and `gauge_frontier` are
# deliberately NOT rungs. They are out-of-sample and structural tests that are
# meaningful at every order, and a rung that only exists above another rung is
# a gate whose count is incomparable across tiers.
ORDER_1PN_GATES: tuple[str, ...] = ("one_body_1pn", "pn1_g00", "pn1_g0i",
                                    "pn1_gij")
ORDER_2PN_GATES: tuple[str, ...] = ("one_body_2pn", "pn2_g00", "pn2_g0i",
                                    "pn2_gij")

# Score offset per unclosed PN order (see the score block in evaluate_ansatz).
# The two caps below bound everything charged WITHIN a tier, and their sum must
# stay strictly under _TIER -- otherwise a hypothesis could climb an order's
# worth of score without closing it and the ladder would stop being an order.
_TIER = 10.0
_ORDER_CAP = 4.0
_EXTRA_CAP = 4.0

_TOL_OF_GATE = {"newtonian": "tol_newton",
                "one_body_1pn": "tol_1pn", "one_body_2pn": "tol_2pn",
                "one_body_3pn": "tol_heldout", "one_body_4pn": "tol_heldout",
                "pn1_g00": "tol_1pn", "pn1_g0i": "tol_1pn", "pn1_gij": "tol_1pn",
                "pn2_g00": "tol_2pn", "pn2_g0i": "tol_2pn", "pn2_gij": "tol_2pn"}


_PROJECTIONS = 4
_fp_basis: dict[int, np.ndarray] = {}


def _fingerprint_block(coeffs: list) -> list[float]:
    """A compact numerical signature of one configuration's full 1/c expansion.

    Storing every coefficient at every field point would put ~7k floats per
    hypothesis into the campaign checkpoints. Instead each coefficient array is
    reduced to a few fixed random projections plus its norm: the map is LINEAR,
    so two ansaetze realising the same metric still fingerprint identically
    (which is the contract proximity relies on), while an accidental collision
    between different metrics has measure zero. ALL orders are kept, including
    the ungraded ones -- two different resummations that agree through 2PN are
    different hypotheses and must stay distinguishable."""
    flat = np.stack([np.ravel(c.real) for c in coeffs])          # (kmax+1, P*16)
    width = flat.shape[1]
    if width not in _fp_basis:
        rng = np.random.default_rng(20260730)
        _fp_basis[width] = rng.standard_normal((_PROJECTIONS, width))
    proj = flat @ _fp_basis[width].T                             # (kmax+1, 4)
    norm = np.linalg.norm(flat, axis=1)[:, None]
    return np.concatenate([proj, norm], axis=1).ravel().tolist()


def _relative(sum_sq_dev: float, sum_sq_ref: float) -> float:
    """||ansatz - reference|| / ||reference||, accumulated over a whole sector.

    A RELATIVE L2 over the sector, rather than a max-norm with a global scale:
    it reads directly as the fraction of that coefficient still missing (an
    ansatz with the channel absent scores exactly 1.0), it is smooth enough to
    give the search a usable gradient instead of tracking whichever single field
    point happens to be worst, and normalising per SECTOR rather than per
    configuration keeps the release configuration -- where v = 0 makes g_0i
    vanish identically -- gradable: the ansatz still has to reproduce the zero.
    """
    return float(np.sqrt(sum_sq_dev) / max(np.sqrt(sum_sq_ref), 1e-30))


def _gauge_residuals(compiled: dict, constants: dict) -> tuple[float, float]:
    """(exact, frontier) harmonic-gauge residuals of the ansatz.

    H^mu = d_nu[sqrt(-g) g^{mu nu}] is computed FROM THE ANSATZ ALONE -- no
    reference metric enters -- so it tests the one thing coefficient matching
    cannot: whether the expression is still a solution above the orders it was
    graded on. An expression assembled as a 1/c polynomial through eps^6 stops
    solving the field equations at eps^7 and is caught here even where no
    held-out reference exists, which is the whole of the two-body frontier.

      exact    -- max over the ONE-BODY configuration and every order in
                  GAUGE_ORDERS_EXACT, in units of the Newtonian g_00. The exact
                  metric there is boosted Schwarzschild on an unaccelerated
                  worldline, so the true value is zero and this is gated.
      frontier -- on the TWO-BODY configurations, the same residual at the first
                  orders the 2PN reference itself fails, DIVIDED by the
                  reference's own violation: 1.0 means "stops solving the field
                  equations exactly where the truncated PN metric does", below 1
                  means the resummation carries genuine structure past eps^6.
    """
    G = constants["G"]
    x = field_points(constants)
    ring = eps_ring(constants["eps_radius"], constants["eps_samples"])
    floors = reference_gauge_floor(constants)

    def metric_fn(cfg_t, xx):
        return metric_on_ring(compiled, cfg_t, xx, G, ring)

    exact = 0.0
    frontier = 0.0
    for cfg, floor in zip(gauge_configurations(constants), floors):
        coeffs = gauge_coefficients(metric_fn, cfg, x, ring, G,
                                    kmax=max(k for _, k in GAUGE_ORDERS_EXACT))
        scale = newtonian_scale(cfg, x, G)
        if cfg["test_mass"]:
            exact = max(exact, max(gauge_component(coeffs, k) / scale
                                   for k in GAUGE_ORDERS_EXACT))
        else:
            frontier = max(frontier,
                           max(gauge_component(coeffs, k) / (scale * max(floor[k], 1e-30))
                               for k in GAUGE_ORDERS_FRONTIER))
    return exact, frontier


def evaluate_ansatz(spec: dict, constants: dict) -> dict:
    """Deterministic evaluation (core.problem EVALUATION CONTRACT).

    Each residual is the relative L2 distance between the ansatz's and the
    reference's 1/c coefficients over a sector (see `_relative`), so it reads as
    the fraction of that coefficient the ansatz still gets wrong."""
    G = constants["G"]
    rho, nring = constants["eps_radius"], constants["eps_samples"]
    x = field_points(constants)
    cfgs = configurations(constants)
    ev = {"ok": True, "error": "", "gates": {}, "checks": {},
          "residuals": {}, "score": float("inf"), "passed": False}
    try:
        compiled = compile_spec(spec)
    except ValueError as exc:
        return {**ev, "ok": False, "error": f"DSL: {exc}"}

    refs = [reference_coefficients(c, x, G) for c in cfgs]

    # acc[key][sector] = [sum |ansatz - ref|^2, sum |ref|^2, sum |contour gap|^2]
    all_keys = (*PN_ORDER_OF, *HELD_OUT_PN_ORDER_OF)
    acc: dict = {key: {"two_body": np.zeros(3), "one_body": np.zeros(3)}
                 for key in all_keys}
    fingerprint: list[float] = []
    try:
        for cfg, ref in zip(cfgs, refs):
            full = ansatz_coefficients(compiled, cfg, x, G, rho, nring)
            got = _graded(full)
            # Second, smaller contour: disagreement means a singularity or a
            # branch cut of the ansatz sits inside the first one. Only the
            # GRADED orders enter: on the tighter contour the eps^10 coefficient
            # carries ~4e-7 of extraction noise (roundoff/rho^k), which would
            # sit a factor of 2 under the radius threshold and reject correct
            # ansaetze.
            alt = _graded(ansatz_coefficients(compiled, cfg, x, G, 0.6 * rho,
                                              nring))
            sector = "one_body" if cfg["test_mass"] else "two_body"
            for key in PN_ORDER_OF:
                acc[key][sector] += (float(np.sum((got[key] - ref[key]) ** 2)),
                                     float(np.sum(ref[key] ** 2)),
                                     float(np.sum((got[key] - alt[key]) ** 2)))
            # HELD-OUT orders: only the one-body sector has ground truth there,
            # and it is the EXACT solution rather than a PN truncation.
            if sector == "one_body":
                held = _held_out(full)
                truth = exact_one_body_coefficients(cfg, x, G, rho, nring)
                for key in HELD_OUT_PN_ORDER_OF:
                    acc[key][sector] += (
                        float(np.sum((held[key] - truth[key]) ** 2)),
                        float(np.sum(truth[key] ** 2)), 0.0)
            fingerprint.extend(_fingerprint_block(full))

        # HELD-OUT SAMPLE. Its own mass ratio, its own separations and its own
        # field points, none of which is named anywhere in the prompts, graded
        # on exactly the coefficients the gates above use. The worst key is
        # taken, as everywhere else, so a 2PN discrepancy cannot hide behind the
        # much larger Newtonian term. No second contour here: `radius_ok` is
        # already established on the graded sample and the check costs a full
        # extraction per configuration.
        hx = heldout_field_points(constants)
        hacc = {key: np.zeros(2) for key in PN_ORDER_OF}
        for cfg in heldout_configurations(constants):
            href = reference_coefficients(cfg, hx, G)
            hgot = _graded(ansatz_coefficients(compiled, cfg, hx, G, rho, nring))
            for key in PN_ORDER_OF:
                hacc[key] += (float(np.sum((hgot[key] - href[key]) ** 2)),
                              float(np.sum(href[key] ** 2)))

        gauge_exact, gauge_frontier = _gauge_residuals(compiled, constants)
    except Exception as exc:
        return {**ev, "ok": False,
                "error": f"evaluation failed ({type(exc).__name__}: {exc})"}

    res = {key: {sec: _relative(a[0], a[1]) for sec, a in sectors.items()}
           for key, sectors in acc.items()}
    radius_gap = max(_relative(a[2], a[1])
                     for sectors in acc.values() for a in sectors.values())

    fp = np.asarray(fingerprint, float)
    finite = bool(np.all(np.isfinite(fp)))
    if not finite:
        return {**ev, "ok": False, "error": "ansatz is not finite on the sample"}

    for gate, (sector, keys) in GATES.items():
        worst = max(res[k][sector] for k in keys)
        ev["gates"][gate] = bool(worst < constants[_TOL_OF_GATE[gate]])
        ev["residuals"][gate] = round(worst, 12)
    # The held-out GAP (see HELDOUT_GATE). Dividing by the graded residual makes
    # the number a statement about generalisation alone: a coefficient that is
    # wrong on both grids cancels to ~1 and is invisible here, which is what
    # keeps this gate independent of the coefficient gates rather than a
    # stricter copy of them. The floor is the coefficient's own gate tolerance,
    # so a sector that PASSES its gate must still pass off the grid.
    _tol_of_key = {0: "tol_newton", 1: "tol_1pn", 2: "tol_2pn"}
    gap = max(_relative(*hacc[key]) / max(res[key]["two_body"],
                                          constants[_tol_of_key[PN_ORDER_OF[key]]])
              for key in PN_ORDER_OF)
    closed_any = any(ev["gates"][g] for g in HELDOUT_PRECONDITION)
    ev["gates"][HELDOUT_GATE] = bool(closed_any
                                     and gap < constants["tol_generalise"])
    ev["residuals"][HELDOUT_GATE] = round(gap, 9) if closed_any else None
    ev["gates"][GAUGE_GATE] = bool(gauge_exact < constants["tol_gauge"])
    ev["residuals"][GAUGE_GATE] = round(gauge_exact, 12)

    # The FRONTIER gate. Above the precondition (see FRONTIER_PRECONDITION for
    # what each of the three refuses), the threshold is what refuses
    # TRANSCRIPTION: the held-out orders and `gauge_one_body` are both computed
    # at m2 = 0, where every interaction term -- being proportional to m1 m2 --
    # vanishes identically, so they say NOTHING about the two-body sector. This
    # is the only test that does. The truncated reference measures 1.0 by
    # definition, and eq. (7.2)'s blocks typed in on top of the exact anchor
    # 3.24 (self-test 7); below `tol_frontier` the closed form is still a
    # solution past the orders it was graded on, which no copied answer achieves.
    frontier_ready = all(ev["gates"][g] for g in FRONTIER_PRECONDITION)
    ev["gates"][FRONTIER_GATE] = bool(
        frontier_ready and gauge_frontier < constants["tol_frontier"])
    # Masked until the precondition holds, because the raw number is what the
    # prompt views expose and 0.000-for-an-empty-metric is exactly the reading
    # the precondition exists to prevent. The unmasked value stays in the
    # checkpoints for post-hoc analysis.
    ev["gauge_frontier_raw"] = round(gauge_frontier, 9)
    ev["gauge_frontier"] = ev["gauge_frontier_raw"] if frontier_ready else None
    ev["residuals"][FRONTIER_GATE] = ev["gauge_frontier"]
    ev["checks"] = {"finite": finite, "radius_ok": bool(radius_gap < 1e-6)}
    ev["radius_gap"] = float(radius_gap)

    rms = lambda keys, sec: float(np.sqrt(np.mean([res[k][sec] ** 2 for k in keys])))
    order1 = tuple(k for k, o in PN_ORDER_OF.items() if o == 1)
    order2 = tuple(k for k, o in PN_ORDER_OF.items() if o == 2)
    held3 = tuple(k for k, o in HELD_OUT_PN_ORDER_OF.items() if o == 3)
    held4 = tuple(k for k, o in HELD_OUT_PN_ORDER_OF.items() if o == 4)
    ops = spec_ops(spec)
    hw = constants["heldout_weight"]
    # THE PN LADDER. Each unclosed order contributes a fixed offset of _TIER that
    # no residual can climb over, so the order below is the only one worth
    # working on and closing it always lowers the score -- even though the newly
    # exposed order starts far from zero. The residual of the CURRENT order
    # leads, alone: the order above is not added, because switching it on at the
    # moment the order below closes is itself a penalty for closing it.
    #
    # A weighted sum over the orders would let the m2 = 0 anchor gates and the
    # two-body interaction gates trade against each other (self-test 9).
    open_order, order_residual = 0, 0.0
    if not ev["gates"]["newtonian"]:
        open_order, order_residual = 3, res[("g00", 2)]["two_body"]
    elif not all(ev["gates"][g] for g in ORDER_1PN_GATES):
        open_order = 2
        order_residual = rms(order1, "two_body") + rms(order1, "one_body")
    elif not all(ev["gates"][g] for g in ORDER_2PN_GATES):
        open_order = 1
        order_residual = rms(order2, "two_body") + rms(order2, "one_body")
    # ANTI-TRANSCRIPTION, charged at EVERY tier rather than only at the bottom.
    # These are not a PN order and do not belong on the ladder: a 1/c polynomial
    # truncated at eps^6 reproduces every graded coefficient of the order it sits
    # in, so it shares its tier and its order residual with the resummation it
    # was truncated from and is a THIRD the length -- charge these only after the
    # ladder is cleared and the description-length term ranks the fake ahead
    # while both are still climbing it (self-tests 6 and 8 measure exactly this).
    # Capped so the whole block stays under the tier gap. `gauge_one_body` is
    # NOT here, having moved to Problem.integrity_gates (see its docstring);
    # `gauge_frontier` is, having come back the other way -- see frontier_excess
    # for why a cap alone would not have refused the empty metric.
    extra = (hw * (rms(held3, "one_body") + rms(held4, "one_body"))
             # Off the graded grid. Only the EXCESS over 1 is charged: a gap of
             # ~1 is a sector that is equally wrong on both grids, which is
             # honest incompleteness and already paid for by the ladder. A
             # correct closed form pays nothing here; a fit pays the cap.
             + constants["generalise_weight"] * (
                 min(max(gap - 1.0, 0.0), 2.0) if closed_any else 0.0)
             # THE FRONTIER, as a gradient. Small on purpose: it must outrank
             # the description-length tiebreak below (which is what deleted the
             # structure that moved it) and stay UNDER the open order's residual
             # differences, or it becomes the next thing that hides pn1_g00.
             # Calibration: see `frontier_weight` in reference.py.
             + constants["frontier_weight"] * frontier_excess(
                 ev["gauge_frontier"], constants)
             + constants["dl_weight"] * ops)
    ev["score"] = float(open_order * _TIER
                        + min(order_residual, _ORDER_CAP)
                        + min(extra, _EXTRA_CAP))
    ev["n_ops"] = ops
    ev["fingerprint"] = fp.tolist()
    ev["passed"] = bool(all(ev["gates"].values()) and all(ev["checks"].values()))
    return ev


def fingerprint_of(evaluation: dict) -> np.ndarray | None:
    fp = (evaluation or {}).get("fingerprint")
    if not fp:
        return None
    arr = np.asarray(fp, float)
    return arr if np.isfinite(arr).all() else None


# ── The exact one-body solution, as a DSL spec ───────────────────────────────

def boosted_schwarzschild_spec() -> dict:
    """Boosted harmonic Schwarzschild written in the channel DSL.

    Schwarzschild in harmonic form, g'_00 = -(1-u)/(1+u) and
    g'_ij = (1+u)^2 d_ij + u^2 (1+u)/(1-u) n'_i n'_j with u = G m/(c^2 r'),
    boosted by v1: with L the boost matrix, g = L^T g' L expands on exactly the
    channels n1n1, n1v1, v1v1, n1, v1 and the isotropic part.

    Rest-frame quantities in the lab alphabet: with K = (gam-1)/v1^2 written as
    gam^2/(c^2(1+gam)) so that it stays finite at v1 = 0 (the release
    configuration has exactly zero velocity),
        d' = r1 (n1 + K (n1.v1) v1),   r' = r1 sqrt(1 + gam^2 (n1.v1)^2/c^2),
        (n'.v1) = (r1/r') gam (n1.v1),  (L n')_i = (r1/r')(n1 + L1 v1)_i,
        L1 = K (1 + gam) (n1.v1).

    This is NOT a seed -- it is the known one-body anchor, used by the self-test
    to show the channel basis is expressive enough and the pipeline sound.
    """
    gam = "(1/sqrt(1 - v1sq/c**2))"
    K = f"({gam}**2/(c**2*(1 + {gam})))"
    rp = f"(r1*sqrt(1 + {gam}**2*n1v1**2/c**2))"
    u = f"(G*m1/(c**2*{rp}))"
    A = f"((1 - {u})/(1 + {u}))"
    B = f"({u}**2*(1 + {u})/(1 - {u}))"
    npv = f"((r1/{rp})*{gam}*n1v1)"                 # n'.v1
    L1 = f"({K}*(1 + {gam})*n1v1)"
    W = f"({B}*(r1/{rp})**2)"
    return {
        "g00": f"1 - {gam}**2*{A} + {gam}**2*((1 + {u})**2*v1sq "
               f"+ {B}*{npv}**2)/c**2",
        "giso": f"(1 + {u})**2 - 1",
        "V_n1": f"-{gam}*{B}*{npv}*(r1/{rp})/c",
        "V_v1": f"{gam}**2*({A} - (1 + {u})**2)/c "
                f"- {gam}*{B}*{npv}*(r1/{rp})*{L1}/c",
        "T_n1n1": W,
        "T_n1v1": f"2*{W}*{L1}",
        "T_v1v1": f"{gam}**2*(-{A} + (1 + {u})**2)/c**2 + {W}*{L1}**2",
    }


if __name__ == "__main__":
    from .reference import DEFAULT_CONSTANTS, boosted_schwarzschild, head_on_config

    C = DEFAULT_CONSTANTS
    X = field_points(C)
    results: dict[str, bool] = {}

    # 1) The DSL and the whole pipeline against an EXACT known solution: the
    #    boosted harmonic Schwarzschild metric must pass every one-body gate.
    # `generalises` and `gauge_frontier` report None until their precondition
    # holds -- the withheld number IS the signal, so it prints as such.
    def _res(e, gate):
        v = e["residuals"].get(gate)
        return "  n/a (withheld)" if v is None else f"{v:.3e}"

    print("[test 1] boosted harmonic Schwarzschild written in the DSL")
    spec = boosted_schwarzschild_spec()
    ev = evaluate_ansatz(spec, C)
    print(f"           ok={ev['ok']} error={ev['error'] or '-'}  "
          f"n_ops={ev.get('n_ops')}")
    for gate, ok in ev["gates"].items():
        print(f"           {'PASS' if ok else 'fail'}  {gate:14s} "
              f"residual = {_res(ev, gate)}")
    print(f"           checks = {ev['checks']}")
    results["DSL expresses the exact one-body solution"] = all(
        ev["gates"][g] for g in ("newtonian", "one_body_1pn", "one_body_2pn",
                                 "one_body_3pn", "one_body_4pn", GAUGE_GATE))
    results["one-body anchor does NOT fake the interaction sector"] = not any(
        ev["gates"][g] for g in ("pn1_g00", "pn2_g00", "pn2_g0i", "pn2_gij"))

    # 2) The channel evaluator against reference.boosted_schwarzschild, which
    #    builds the same metric by explicit Lorentz transformation rather than
    #    through the DSL -- an independent check of the contraction bookkeeping.
    print("\n[test 2] DSL metric == explicitly boosted metric (m2 = 0)")
    cfg = head_on_config(C, 3.0, 6.0, test_mass=True)
    compiled = compile_spec(spec)
    ring = eps_ring(C["eps_radius"], C["eps_samples"])
    mine = metric_on_ring(compiled, cfg, X, C["G"], ring)
    theirs = np.stack([boosted_schwarzschild(cfg["m1"], cfg["y1"], cfg["v1"],
                                             X, e, C["G"]) for e in ring])
    err = float(np.max(np.abs(mine - theirs)))
    print(f"           max |difference| on the contour = {err:.2e}")
    results["DSL contraction == explicit Lorentz transformation"] = err < 1e-10

    # 3) Every channel must be visible to the score: a channel the gates cannot
    #    see is a free parameter the search would waste rounds on.
    print("\n[test 3] every channel moves at least one graded residual")
    base = evaluate_ansatz({"g00": "2*G*m1/(r1*c**2)"}, C)
    dead = []
    for ch in CHANNELS:
        probe = {"g00": "2*G*m1/(r1*c**2)"}
        probe[ch] = "0.37*G*m1/(r1*c**2)" if ch != "g00" else "2.5*G*m1/(r1*c**2)"
        pv = evaluate_ansatz(probe, C)
        if not pv["ok"] or abs(pv["score"] - base["score"]) < 1e-9:
            dead.append(ch)
    print(f"           {len(CHANNELS)} channels, score-invisible: {dead}")
    results["no score-invisible channel"] = not dead

    # 4) A malformed channel must be rejected, never silently graded.
    print("\n[test 4] DSL rejects what it cannot mean")
    bad = {"g00": "2*G*mystery/(r1*c**2)", "T_n1n1": "1/", "nope": "1.0",
           "giso": "wobble(r1)"}
    kept, dropped = clamp_spec(bad)
    print(f"           kept={list(kept)}  dropped={ {k: v[:44] for k, v in dropped.items()} }")
    results["malformed channels are dropped"] = not kept and len(dropped) == 4

    # 5) The FRONTIER is reachable. Tests 1-2 only show the one-body anchor is
    #    expressible; a gate no expression can close would make the campaign
    #    unwinnable by construction. Add the interaction terms of eq. (7.2) to
    #    the anchor -- one scalar gate and one tensor gate -- and they must go
    #    to EXACTLY zero residual. This is the sharpest available check that
    #    the channel basis, the half + (1 <-> 2) assembly and the sign and
    #    factor conventions all line up with the reference, since any mismatch
    #    would leave a finite residual instead.
    print("\n[test 5] frontier gates are reachable (anchor + eq. (7.2) "
          "interaction terms)")
    g00_int = ("G**2*m1*m2*(-2/(r1*r2) - r1/(2*r12**3) + r1**2/(2*r2*r12**3)"
               " - 5/(2*r2*r12))/c**4")
    gij_int = ("G**2*m1*m2*(2/(r1*r2) - r1/(2*r12**3) + r1**2/(2*r2*r12**3)"
               " - 5/(2*r1*r12) + 4/(r12*S))/c**4")
    closed = {**spec,
              "g00": f"{spec['g00']} + {g00_int}",
              "giso": f"{spec['giso']} + {gij_int}",
              "T_n12n12": "-4*G**2*m1*m2*(1/S**2 + 1/(r12*S))/c**4",
              "T_n1n2": "4*G**2*m1*m2/(S**2*c**4)",
              "T_n1n12": "8*G**2*m1*m2/(S**2*c**4)"}
    cev = evaluate_ansatz(closed, C)
    for gate in ("pn1_g00", "pn2_gij"):
        print(f"           {'PASS' if cev['gates'][gate] else 'fail'}  "
              f"{gate:8s} residual = {cev['residuals'][gate]:.3e}")
    print(f"           gates now {sum(cev['gates'].values())}/{len(GATE_NAMES)} "
          f"(pn2_g00 and pn2_g0i need the long eps^6 blocks, not added here)")
    results["frontier gates are reachable"] = (cev["gates"]["pn1_g00"]
                                               and cev["gates"]["pn2_gij"])

    # 6) ANTI-TRANSCRIPTION. The cheat this grading exists to refuse: take the
    #    exact one-body solution and replace every channel by its Taylor
    #    polynomial in 1/c through eps^6 -- which is what typing the known PN
    #    metric in produces. It reproduces every coefficient the 2PN reference
    #    grades, to 1e-12, and it is a THIRD the length, so on the graded orders
    #    alone the description-length term makes it the better hypothesis. The
    #    held-out orders and the gauge identity must see through it, and the
    #    exact form must end up ranked ahead: strictly more gates, lower score.
    print("\n[test 6] a 1/c polynomial does not beat the resummation it came from")
    eps_sym = sympy.Symbol("eps", positive=True)
    c_sym = _SYMBOLS["c"]

    def _truncate(text, kmax=6):
        e = parse_channel(text).subs(c_sym, 1 / eps_sym)
        ser = sympy.series(sympy.together(e), eps_sym, 0, kmax + 1).removeO()
        return str(sympy.expand(ser).subs(eps_sym, 1 / c_sym))

    fake = {name: _truncate(text) for name, text in spec.items()}
    fev = evaluate_ansatz(fake, C)
    graded_2pn = ("newtonian", "one_body_1pn", "one_body_2pn",
                  "pn1_g0i", "pn1_gij")
    same = max(abs(fev["residuals"][g] - ev["residuals"][g]) for g in graded_2pn)
    caught = [g for g in ("one_body_3pn", "one_body_4pn", GAUGE_GATE)
              if ev["gates"][g] and not fev["gates"][g]]
    print(f"           n_ops {ev['n_ops']} -> {fev['n_ops']}, and it matches the "
          f"2PN-graded residuals to {same:.1e}")
    print(f"           caught by: {caught}")
    print(f"           gates {sum(ev['gates'].values())} vs {sum(fev['gates'].values())}, "
          f"score {ev['score']:.4f} vs {fev['score']:.4f}")
    results["1/c truncation is indistinguishable on the graded orders"] = same < 1e-9
    results["1/c truncation is caught by held-out orders AND by the gauge test"] = (
        {"one_body_3pn", "one_body_4pn", GAUGE_GATE} <= set(caught))
    results["1/c truncation ranks behind the exact form"] = (
        sum(fev["gates"].values()) < sum(ev["gates"].values())
        and fev["score"] > ev["score"])

    # 7) THE FRONTIER GATE. Tests 5-6 protect the anchor; both are computed at
    #    m2 = 0, where every interaction term vanishes, so neither says anything
    #    about the two-body sector. `gauge_frontier` is the only test that does,
    #    and it has to refuse two different fakes at once: an EMPTY metric,
    #    whose H^mu is small because it contains nothing, and a TRANSCRIPTION of
    #    eq. (7.2), whose H^mu gives up exactly where the reference's does.
    print("\n[test 7] the frontier gate refuses both emptiness and transcription")
    g00_4_int = ("G**2*m1*m2*(-2/(r1*r2) - r1/(2*r12**3) + r1**2/(2*r2*r12**3)"
                 " - 5/(2*r2*r12))")
    transcribed = {
        **spec,
        "g00": f"({spec['g00']}) + ({g00_4_int})/c**4",
        "giso": f"({spec['giso']}) + ({gij_int})",
        "V_v1": f"({spec['V_v1']}) + (G**2*m1*m2*(3*r1/r12**3 - 2*r2/r12**3"
                " - r2**2/(r1*r12**3) - 3/(r1*r12) + 8/(r2*r12)"
                " - 4/(r12*S)))/c**5",
        "V_n1": f"({spec['V_n1']}) + (G**2*m1*m2/S**2*(-16*n12v1 + 12*n12v2"
                " - 16*n2v1 + 12*n2v2))/c**5",
        "V_n12": "(G**2*m1*m2*(-6*n12v12*r1/r12**3 - 4*n1v1/r12**2"
                 " + 12*n1v1/S**2 - 16*n1v2/S**2"
                 " + 4*n12v1/S*(1/S + 1/r12)))/c**5",
        "T_n12n12": "-4*G**2*m1*m2*(1/S**2 + 1/(r12*S))/c**4",
        "T_n1n2": "4*G**2*m1*m2/(S**2*c**4)",
        "T_n1n12": "8*G**2*m1*m2/(S**2*c**4)",
    }
    for label, probe_spec in (("empty-ish", {"g00": "1e-8*G*m1/(r1*c**2)"}),
                              ("exact anchor", spec),
                              ("eq. (7.2) transcribed", transcribed)):
        pev = evaluate_ansatz(probe_spec, C)
        print(f"           {label:22s} gates {sum(pev['gates'].values()):2d}/"
              f"{len(GATE_NAMES)}  {FRONTIER_GATE}="
              f"{'PASS' if pev['gates'][FRONTIER_GATE] else 'fail'}  "
              f"reported={pev['gauge_frontier']}  raw={pev['gauge_frontier_raw']}  "
              f"score={pev['score']:.4f}")
        results[f"frontier gate refuses: {label}"] = not pev["gates"][FRONTIER_GATE]
    # The empty metric must not be able to BUY score with its small H^mu either:
    # before the precondition was added it collected the full gauge discount.
    empty = evaluate_ansatz({"g00": "1e-8*G*m1/(r1*c**2)"}, C)
    results["empty metric is not rewarded for its small H^mu"] = (
        empty["gauge_frontier"] is None and empty["gauge_frontier_raw"] < 0.1)

    # 8) THE HELD-OUT SAMPLE. Every gate but this one is measured on the grid
    #    the task text prints, so "passes pn1_g00" and "has the right pn1_g00"
    #    are not the same statement. The detector: take the CORRECT 1PN
    #    interaction block and multiply it by 1 + k(r12-12)(r12-9)(r12-6), which
    #    is exactly 1 at all three graded separations and nowhere else. It is a
    #    perfect fit on the graded sample and wrong everywhere off it -- which
    #    is what a fitted resummation looks like, only cleaner.
    print("\n[test 8] the held-out sample catches a fit that the graded grid cannot")
    fitted = {**spec,
              "g00": f"({spec['g00']}) + ({g00_int})"
                     "*(1 + 0.1*(r12 - 12)*(r12 - 9)*(r12 - 6))"}
    honest = {**spec, "g00": f"({spec['g00']}) + ({g00_int})"}
    hev, fev2 = evaluate_ansatz(honest, C), evaluate_ansatz(fitted, C)
    for label, e in (("correct block", hev), ("same block, fitted", fev2)):
        print(f"           {label:20s} pn1_g00={e['residuals']['pn1_g00']:.2e} "
              f"{'PASS' if e['gates']['pn1_g00'] else 'fail'}   "
              f"{HELDOUT_GATE}={_res(e, HELDOUT_GATE)} "
              f"{'PASS' if e['gates'][HELDOUT_GATE] else 'fail'}   "
              f"score={e['score']:.4f}")
    results["a correct block passes the held-out sample"] = (
        hev["gates"]["pn1_g00"] and hev["gates"][HELDOUT_GATE])
    results["a fit passes the graded grid and FAILS the held-out sample"] = (
        fev2["gates"]["pn1_g00"] and not fev2["gates"][HELDOUT_GATE])
    results["the fit is also ranked behind on score"] = fev2["score"] > hev["score"]

    # 9) THE LADDER. The regression this scoring exists to prevent, and the one
    #    a weighted sum with a flat missed-gate count in front of it cannot:
    #    progress on the OPEN order must outrank progress on an order above it,
    #    even when the latter closes strictly more gates. Under the flat count a
    #    campaign held pn1_g00 = 0.417 for five rounds while every accepted move
    #    bought m2 = 0 anchor gates and 2PN tensor blocks, because those were
    #    what the count could see.
    print("\n[test 9] the open PN order outranks gates above it")
    partial_1pn = {**spec, "g00": f"({spec['g00']}) + 0.75*({g00_int})"}
    more_gates = {**spec,
                  "giso": f"{spec['giso']} + {gij_int}",
                  "T_n12n12": "-4*G**2*m1*m2*(1/S**2 + 1/(r12*S))/c**4",
                  "T_n1n2": "4*G**2*m1*m2/(S**2*c**4)",
                  "T_n1n12": "8*G**2*m1*m2/(S**2*c**4)"}
    aev, bev = evaluate_ansatz(partial_1pn, C), evaluate_ansatz(more_gates, C)
    for label, e in (("3/4 of the 1PN block", aev), ("2PN tensor blocks", bev)):
        print(f"           {label:21s} pn1_g00={e['residuals']['pn1_g00']:.3f} "
              f"gates={sum(e['gates'].values()):2d}/{len(GATE_NAMES)} "
              f"score={e['score']:.4f}")
    # The premise: the flat count really does prefer the 2PN work, so this is a
    # live inversion and not a comparison the old key would have got right too.
    results["the 2PN move is the one a flat gate count prefers"] = (
        sum(bev["gates"].values()) > sum(aev["gates"].values()))
    results["...but the open 1PN order outranks it on score"] = (
        aev["score"] < bev["score"])

    # 10) THE FRONTIER GRADIENT. The regression this term exists to prevent, and
    #     the one a step function cannot: `gauge_frontier` is the only measure of
    #     the interaction sector, nothing passes it, so as a binary it ordered
    #     NOTHING while the description-length term charged every node spent on
    #     it. In one campaign the local search ranked `T_n12n12:set=0` first,
    #     deleting 9 nodes of the structure carrying the frontier residual down
    #     from the bare anchor's 4.754. Replayed here on the same two specs.
    print("\n[test 10] structure that only gauge_frontier can see is not deleted")
    S_term = "-4*G**2*m1*m2/(c**4*S**2)"
    parent_g00 = (f"{spec['g00']} - 2*G**2*m1*m2/(c**4*r1*r2)"
                  " - 2*G**2*m1*m2/(c**4*r1*r12)")
    keep = {**spec, "g00": parent_g00, "T_n12n12": S_term}
    drop = {**spec, "g00": parent_g00}
    kev, dev = evaluate_ansatz(keep, C), evaluate_ansatz(drop, C)
    for label, e in (("keeps T_n12n12", kev), ("deletes it", dev)):
        print(f"           {label:15s} n_ops={e['n_ops']:4d} "
              f"pn1_g00={e['residuals']['pn1_g00']:.4f} "
              f"{FRONTIER_GATE}={e['gauge_frontier']} score={e['score']:.4f}")
    # The premise: the deletion really is shorter and really does cost nothing
    # the coefficient gates can see, so this is a live inversion and not a
    # comparison the description-length term would have got right anyway.
    results["deleting the frontier structure is shorter and coefficient-neutral"] = (
        dev["n_ops"] < kev["n_ops"]
        and abs(dev["residuals"]["pn1_g00"] - kev["residuals"]["pn1_g00"]) < 1e-9)
    results["...it measurably worsens gauge_frontier"] = (
        dev["gauge_frontier"] > kev["gauge_frontier"])
    results["...and it now LOSES on score"] = dev["score"] > kev["score"]

    #     The two ways the term could be worse than no term at all. It must not
    #     pay for emptiness -- an unearned reading is charged the MAXIMUM, since
    #     H^mu is absolute and the empty metric's 0.000 is the best raw value on
    #     the scale, not the worst -- and it must stay UNDER the open order's
    #     residual, or it becomes the next quantity that hides pn1_g00.
    results["an unearned frontier reading is charged in full"] = (
        frontier_excess(None, C) == 1.0
        and frontier_excess(C["frontier_anchor"], C) == 1.0
        and frontier_excess(C["tol_frontier"], C) == 0.0)
    #     The tension is live rather than hypothetical: test 9's `partial_1pn`
    #     sits at a BETTER gauge_frontier than the two specs above (2.751 vs
    #     2.905) on a WORSE pn1_g00 (0.186 vs 0.066) -- correct interaction
    #     coefficients and a low field-equation residual are not the same
    #     direction. The open order has to win that pair, or the frontier term
    #     has merely replaced description length as the thing hiding pn1_g00.
    print(f"           vs test 9's 3/4 block: pn1_g00={aev['residuals']['pn1_g00']:.4f} "
          f"{FRONTIER_GATE}={aev['gauge_frontier']} score={aev['score']:.4f}")
    results["the frontier term does not outrank the open order's residual"] = (
        aev["gauge_frontier"] < kev["gauge_frontier"]
        and kev["residuals"]["pn1_g00"] < aev["residuals"]["pn1_g00"]
        and kev["score"] < aev["score"])
    # ...and it cannot climb a PN tier, being inside the capped `extra` block.
    results["the frontier term cannot buy a PN tier"] = (
        _ORDER_CAP + _EXTRA_CAP < _TIER)

    print("\n" + "-" * 68)
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    raise SystemExit(0 if all(results.values()) else 1)
