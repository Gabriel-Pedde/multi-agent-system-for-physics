"""
The head-on binary metric problem as a Problem plugin (core/problem.py contract).

A hypothesis is a CLOSED-FORM ANALYTIC METRIC for two black holes released from
rest and falling head-on: a set of expressions, one per channel of the tensor
decomposition (see headon/ansatz.py), written in a fixed alphabet of geometric
scalars that includes c -- so a hypothesis is a resummation, not an
order-by-order table of PN coefficients.

The deterministic pipeline is the ground truth: the evaluator Taylor-expands the
proposed metric in eps = 1/c on a Cauchy contour and compares every coefficient
against the known 2PN harmonic-coordinate metric of two point masses (Blanchet,
Faye & Ponsot, PRD 58, 124002 (1998), eq. 7.2), which headon/reference.py
validates against the exact boosted-Schwarzschild one-body limit, the harmonic
gauge condition, an independent 1PN derivation and the near-zone cancellations.

The search has a natural anchor/frontier split. The one-body sector is known in
closed form (boosted harmonic Schwarzschild) and is graded by its own gates; so
are the two 1PN coefficients that carry no interaction content at all (g_0i at
eps^3 and g_ij at eps^2). What is left -- the O(G^2 m1 m2) and O(G^3 m1^2 m2)
structure of g_00 at 1PN and of all three components at 2PN -- is the frontier,
and no seed touches it.

Matching those coefficients is necessary but not sufficient, because a Laurent
polynomial in 1/c truncated at eps^6 matches all of them by transcription. Two
further gates ask for what a truncation cannot give: `one_body_3pn`/
`one_body_4pn` grade eps^6..eps^10 of the one-body sector against the EXACT
solution, and `gauge_one_body` requires the harmonic-gauge identity -- computed
from the proposed metric with no reference involved -- to vanish order by order.
A third, `generalises`, re-grades the same coefficients on a held-out sample --
another mass ratio, other separations, other field points, none of them in any
prompt -- as a RATIO to the graded residual, so it fires only on a coefficient
that is exact on the graded grid and wrong off it. That is a fit.

Those first two live at m2 = 0, though, where every interaction term vanishes:
they protect the anchor and say nothing about the frontier, so transcribing the
2PN interaction sector passes them. `gauge_frontier` is the gate that protects
the frontier -- the same harmonic-gauge identity on the TWO-BODY configurations at
the first orders the truncated reference itself fails, normalised by that
reference's own violation, so that the truncated reference sits at 1.0 and only a
closed form still solving the field equations past 2PN gets under the threshold.
It is withheld until the anchor is closed, since an empty metric satisfies the
identity trivially. See headon/ansatz.py (ANTI-TRANSCRIPTION) and self-tests 6-7.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from pydantic import AliasChoices, BaseModel, Field, field_validator

from ..core.problem import Problem
from .ansatz import (
    CHANNEL_MEANING,
    CHANNELS,
    FUNCTIONS,
    GATE_NAMES,
    MAX_OPS_PER_CHANNEL,
    MAX_OPS_TOTAL,
    SCALAR_MEANING,
    SCALARS,
    channel_syntax_ok,
    clamp_spec,
    evaluate_ansatz,
    fingerprint_of,
    parse_channel,
    spec_ops,
)
from .reference import DEFAULT_CONSTANTS

_CHANNEL_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*(.+?)\s*$")

_DSL_DOC = (
    "a closed-form expression in the alphabet "
    f"{list(SCALARS)}, combined with + - * / ** and the functions "
    f"{sorted(FUNCTIONS)}. `c` IS in the alphabet and that is the point: write "
    "the resummed expression, not its PN expansion. Plain numbers only (no "
    f"symbols outside the alphabet); at most {MAX_OPS_PER_CHANNEL} nodes per "
    f"channel and {MAX_OPS_TOTAL} in total"
)


def _as_block(v) -> str:
    """Coerce a channel sector to the 'channel: expression' text block the schema
    asks for. Models that emit it as a mapping, or as a list of {channel, expr}
    objects, are converted rather than dropped: an empty sector is a metric with
    no physics in it, so it must never be the silent outcome of a format slip."""
    if isinstance(v, dict):
        return "\n".join(f"{k}: {s}" for k, s in v.items())
    if isinstance(v, (list, tuple)):
        lines = []
        for item in v:
            if isinstance(item, dict):
                name = item.get("channel") or item.get("name") or item.get("target")
                expr = (item.get("expression") or item.get("expr")
                        or item.get("value"))
                lines.append(f"{name}: {expr}" if name else str(expr or ""))
            else:
                lines.append(str(item))
        return "\n".join(lines)
    return str(v or "")


def _as_expr(v) -> str:
    """Coerce ONE edit's payload to a plain expression string. Unlike _as_block
    this is a single channel's expression, so a mapping is unwrapped rather than
    rendered as 'key: value' text, which would not parse as an expression."""
    if isinstance(v, dict):
        for key in ("expression", "expr", "value"):
            if key in v:
                return str(v[key])
        return ""
    if isinstance(v, (list, tuple)):
        return str(v[0]) if len(v) == 1 else ""
    return "" if v is None else str(v)


def _join_continuations(parts: list[str]) -> str:
    """One channel's header line plus the lines under it -> its expression.

    The longest PREFIX that is syntactically complete wins. That glues a wrapped
    expression back together, and leaves a line of prose after a finished one
    where it was -- prose does not parse onto the end of an expression, so the
    shorter prefix wins there. If nothing parses the whole join is returned, so
    the caller reports the real error rather than one manufactured by cutting
    the text somewhere arbitrary."""
    for k in range(len(parts), 0, -1):
        candidate = " ".join(parts[:k])
        if channel_syntax_ok(candidate):
            return candidate
    return " ".join(parts)


def parse_channel_block(text) -> dict:
    """'channel: expression' lines -> {channel: expression}.

    An expression may WRAP over the lines beneath its header. One line per
    channel is what the schema asks for, but a model writing a 600-node g00
    breaks it across lines anyway, and matching a line at a time kept the header
    line ALONE -- an expression cut mid-parenthesis, which clamp_spec then
    dropped as "cannot parse (TokenError: unexpected EOF in multi-line
    statement)". The message pointed at the DSL while the expression was fine.
    """
    blocks: list[tuple[str, list[str]]] = []
    for line in _as_block(text).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _CHANNEL_LINE.match(line)
        if m and m.group(1) in CHANNELS:
            blocks.append((m.group(1), [m.group(2)]))
        elif blocks:
            blocks[-1][1].append(stripped)
    return {name: _join_continuations(parts) for name, parts in blocks}


class MetricProposal(BaseModel):
    family: str = Field(description="short label for this metric family")
    channels: str = Field(
        description="REQUIRED, and the hypothesis is nothing without it: the "
                    "closed-form metric, as ONE LINE PER CHANNEL "
                    "'channel: <expression>'. Write only the BODY-1 half -- the "
                    "evaluator adds the 1 <-> 2 image itself. Example of the "
                    "exact format expected:\n"
                    "g00: 2*G*m1/(r1*c**2)/(1 + G*m1/(r1*c**2))\n"
                    "giso: (1 + G*m1/(r1*c**2))**2 - 1\n"
                    "V_v1: -4*G*m1/(r1*c**3)\n"
                    "T_v1v1: 4*G*m1/(r1*c**4)\n"
                    "T_n12n12: -4*G**2*m1*m2/(c**4*S**2)\n"
                    f"Channels come from {list(CHANNELS)}; a channel you leave "
                    "out is identically zero. 'g00' must be present or the "
                    f"metric has no Newtonian limit. Each expression is: {_DSL_DOC}")
    rationale: str = Field(
        description="one line: the structural bet this closed form makes")

    @field_validator("channels", mode="before")
    @classmethod
    def _block(cls, v):
        return _as_block(v)


class MetricEdit(BaseModel):
    # validation_alias: smaller models regularly emit "param"/"name" for "target".
    target: str = Field(
        description=f"a channel from {list(CHANNELS)}",
        validation_alias=AliasChoices("target", "param", "name", "channel"),
    )
    op: str = Field(
        default="set",
        description="'set' (or 'include') REPLACES that channel's closed-form "
                    "expression; 'append' ADDS a term to what is already there, "
                    "leaving the rest of the channel untouched -- the move to "
                    "use when putting interaction structure on top of a "
                    "one-body sector that must survive intact; 'exclude' drops "
                    "the channel, which sets it to zero")
    # validation_alias: without it a model emitting the natural
    # {"target": ..., "expression": ...} shape validates CLEANLY into value=""
    # (the default drops `value` from the schema's required list), and
    # apply_moves then discards the move under `not value` -- an evolution slot
    # lost with no exception, no clamp print and no `refused` entry. That exact
    # payload shape is what turb's models emitted on 3 of 3 evolve probes; there
    # pydantic rejected it loudly, here it would pass silently.
    # `value` stays optional because 'exclude' legitimately carries no payload.
    value: str = Field(
        default="",
        description=f"for 'set'/'include': the channel's expression, {_DSL_DOC}",
        validation_alias=AliasChoices("value", "expression", "expr", "new_value"))

    @field_validator("value", mode="before")
    @classmethod
    def _expr(cls, v):
        return _as_expr(v)


class MetricEdits(BaseModel):
    rationale: str = Field(
        description="1-2 sentences: which gate/failure these moves target and why")
    edits: list[MetricEdit] = Field(description="metric moves to apply")


class HeadOnMetricProblem(Problem):
    name = "headon_metric"
    proposal_model = MetricProposal
    edits_model = MetricEdits
    corpus_dir = Path(__file__).resolve().parent / "corpus"
    # Fingerprints are random projections of the whole 1/c expansion; two
    # ansaetze agreeing to 1e-6 relative there are the same metric.
    fingerprint_rtol = 1e-6

    system_primer = """You are one agent in an automated "AI co-scientist" searching for NEW CLOSED-FORM ANALYTIC \
EXPRESSIONS for the spacetime metric of a DYNAMICAL binary: two nonspinning black holes released from rest at \
separation r0 and falling head-on toward each other along the z axis, in the centre-of-mass frame and in HARMONIC \
coordinates. A hypothesis IS a closed-form metric.

HYPOTHESIS SPACE. The metric is assembled as flat space plus a "body 1" half plus its 1 <-> 2 image (the evaluator \
adds the image, so the relabelling symmetry is free and cannot be got wrong):
    g_00 = -1  + [g00]                              + (1 <-> 2)
    g_0i =       sum_V [V_*] V^i                    + (1 <-> 2)
    g_ij = d_ij + [giso] d_ij + sum_T [T_*] T^(ij)  + (1 <-> 2)
The bracketed CHANNELS are yours: for each you propose a closed-form scalar expression in a fixed alphabet of \
geometric scalars -- r1, r2, r12, S = r1+r2+r12, the velocity projections (n1.v1), (n12.v12), the invariants v1^2, \
(v1.v2), the masses, G, AND c. Because c is in the alphabet, a hypothesis is a RESUMMATION -- sqrt, exponential, \
rational forms, anything analytic -- not a table of PN coefficients. A channel you leave out is identically zero. \
The kinematics is fixed and c-independent: positions and velocities come from the Newtonian head-on infall, and \
the expansion is taken of your metric FUNCTIONAL at fixed (y_a, v_a).

SCORE (deterministic; the LLM never grades correctness). The evaluator Taylor-expands your metric in eps = 1/c on a \
Cauchy contour and compares EVERY coefficient with the KNOWN 2PN harmonic-coordinate metric of two point masses \
(Blanchet-Faye-Ponsot 1998), coefficient by coefficient, at several separations along the infall, two mass ratios \
and six near-zone field points. The graded coefficients are the standard PN metric: eps^2 of g_00 (Newtonian); \
eps^4 of g_00, eps^3 of g_0i, eps^2 of g_ij (1PN); eps^6 of g_00, eps^5 of g_0i, eps^4 of g_ij (2PN). Each residual \
is a RELATIVE L2 distance, so it reads directly as the fraction of that coefficient you still get wrong: a channel \
left at zero scores exactly 1.0.

ANCHOR vs FRONTIER -- this is the whole structure of the problem. Three graded coefficients carry no two-body \
interaction content whatsoever and are closed by getting ONE body right: g_0i at eps^3 and g_ij at eps^2 are pure \
one-body terms, and the entire one-body sector has a known exact closed form (boosted harmonic Schwarzschild: \
Schwarzschild in harmonic form, Lorentz-boosted by v_a). Reproducing it EXACTLY -- not to 2PN, exactly -- closes \
`newtonian`, `one_body_1pn`, `one_body_2pn`, `one_body_3pn`, `one_body_4pn`, `pn1_g0i`, `pn1_gij` and \
`gauge_one_body`: eight of the fourteen gates, from one closed form you can write down. That is the ANCHOR, and it \
is a warm-up, not the discovery. What remains is the FRONTIER: the O(G^2 m1 m2) and O(G^3 m1^2 m2) INTERACTION \
structure in g_00 at 1PN and in all three components at 2PN. No seed touches it.

WRITING OUT THE PN SERIES DOES NOT WORK, AND IS DETECTED. The obvious way to match the graded coefficients is to \
type the known PN metric in as a polynomial in 1/c and stop at eps^6. Two parts of the grading exist precisely to \
refuse that, and both are things a truncated series cannot do:
  * HELD-OUT ORDERS. In the one-body sector the exact solution -- boosted harmonic Schwarzschild -- is known at \
EVERY order, so eps^6 through eps^10 are graded too, against that exact metric (`one_body_3pn`, `one_body_4pn`). \
This is not extra PN input: it is the same one-body closed form, continued past where the 2PN reference stops. An \
expression truncated at eps^6 has zero there and scores exactly 1.0.
  * THE FIELD EQUATIONS. H^mu = d_nu[sqrt(-g) g^{mu nu}] is computed from YOUR metric alone, with no reference \
involved, and in harmonic coordinates it must vanish order by order. `gauge_one_body` gates it on the one-body \
configuration, where the exact answer really does give zero at every order.

BUT BOTH OF THOSE LIVE AT m2 = 0, and every interaction term is proportional to m1 m2 and vanishes there. They \
protect the ANCHOR -- which is a known closed form either way -- and they say NOTHING about the interaction sector. \
Writing out the 2PN interaction blocks as a polynomial passes all of them. One gate protects the frontier:
  * `gauge_frontier`. The same field-equation residual, on the TWO-BODY configurations, at eps^6 (mu=i) and eps^7 \
(mu=0) -- the first orders where the TRUNCATED 2PN reference itself stops solving the field equations -- divided by \
the reference's own violation there. So gauge_frontier = 1.0 means "gives up exactly where the truncated PN metric \
does", which is what transcribing the known 2PN interaction sector measures, and it FAILS the gate. Passing it \
means below 0.8: your closed form is still a solution at orders it was never graded on. It is only evaluated once \
`newtonian`, `one_body_1pn` and `gauge_one_body` already pass -- an empty metric has a small H^mu because it \
contains nothing, and that is not a discovery -- and until then it reports `null` rather than a number. NOTHING \
KNOWN PASSES THIS GATE. It is the one place in this problem where nothing is being copied from a known answer, and \
it is the only gate that a correct resummation can close and a correct transcription cannot. Because of that it is \
the one gauge residual that is also SCORED, continuously and not only at the threshold: the score charges the \
fraction of the bare anchor's own violation (4.754) you have not resummed away, so driving gauge_frontier down pays \
before it passes -- and an ansatz that has not met the precondition is charged the FULL amount, since an unearned \
reading must never be cheaper than a measured bad one. The term is deliberately small: it outranks the \
description-length tiebreak and stays under the open PN order's residual, so it decides between ansaetze that match \
the graded coefficients equally well. It never lets you buy a PN tier.

REASON FROM, NOT AROUND. The interaction sector is where the field equations are genuinely nonlinear, and its \
building block is S = r1 + r2 + r12: the nonlinear two-body Poisson integrals of the harmonic-gauge field equations \
close on S, so structures like 1/S^2, 1/(r12 S), r12/(r1 r2 S) are the honest vocabulary there, while a product of \
one-body potentials like 1/(r1 r2) is what the SQUARE of the linear solution gives. A resummation is only worth \
proposing if it says something at more than one order: an expression tuned to eps^4 alone is a fit, whereas one \
whose expansion lands on eps^4 AND eps^6 across both mass ratios and every separation is a derivation.

AND THE GRADED SAMPLE IS NOT THE WHOLE SAMPLE. Everything above is measured at the separations, mass ratios and \
field points named in the task -- 36 numbers per coefficient, few enough that an expression carrying enough free \
structure can be FITTED to them instead of derived. `generalises` re-grades the same coefficients on a held-out \
sample: a different mass ratio, separations BETWEEN the graded ones, and field points elsewhere in the near zone. \
Those values are not disclosed and cannot be tuned against. It reports the held-out residual as a RATIO to the \
graded one, so a coefficient you get wrong everywhere sits near 1 and costs nothing -- it only fires on a \
coefficient you get exactly right on the graded grid and wrong off it, which is the signature of a fit. A correct \
closed form passes it for free. It is awarded only once at least one interaction coefficient (pn1_g00 or a pn2_*) \
is closed, and reports `null` before that.

GATES (you are ranked on how many you MISS): newtonian, one_body_1pn, one_body_2pn, one_body_3pn, one_body_4pn, \
pn1_g00, pn1_g0i, pn1_gij, pn2_g00, pn2_g0i, pn2_gij, generalises, gauge_one_body, gauge_frontier. CHECKS (shown \
and required, not counted): finite; radius_ok -- the expansion is \
re-extracted on a second contour and must agree, so an expression with a pole or a branch cut in the way is \
rejected rather than graded on a wrong series."""

    generate_guidance = (
        "Propose ONE NEW closed-form metric with a genuine structural bet, "
        "writing it into the `channels` FIELD, one 'channel: <expression>' per "
        "line -- not into the rationale. The field must be non-empty and must "
        "include g00. Differ from the existing ansaetze STRUCTURALLY -- which "
        "resummation, which scalars the interaction sector is built from, "
        "whether the channels of one body are locked together by a common "
        "profile (as in a Kerr-Schild form) or free -- never by nudging a "
        "numerical prefactor, which is the fit degree of freedom. Write only "
        "the BODY-1 half; the 1 <-> 2 image is added for you, so do not write "
        "both. Two facts worth using rather than rediscovering: the one-body "
        "sector has an exact closed form and closes five gates on its own, and "
        "the interaction sector's natural variable is S = r1 + r2 + r12. Plain "
        "numbers in the expressions (no undefined symbols)."
    )
    reflect_guidance = (
        "Judge the CLOSED FORM, not the arithmetic: is a failing gate "
        "structural (the wrong resummation, an interaction sector built from "
        "products of one-body potentials where the nonlinear integrals demand "
        "S, a missing tensor channel) and fixable, or is this ansatz redundant "
        "with a stronger one? "
        "Put what survives editing in strengths and what an edit must fix in "
        "weaknesses; reserve concern='fatal' for a defect no edit to this "
        "ansatz could repair."
    )
    evolve_guidance = (
        "Target the dominant failing gate. one_body_* or pn1_g0i/pn1_gij: the "
        "ANCHOR is still open -- fix the one-body sector first, it closes eight "
        "gates and everything else is graded on top of it (it needs both the "
        "nonlinearity in G m_a/(c^2 r_a) and the exact velocity dependence, "
        "which means the n1n1, n1v1 and v1v1 tensor channels, not just the "
        "isotropic one). one_body_3pn/one_body_4pn/gauge_one_body failing while "
        "one_body_1pn and one_body_2pn pass is the signature of a one-body "
        "sector written as a SERIES in 1/c: the fix is not another term, it is "
        "to replace it by the exact closed form, e.g. the harmonic "
        "(1 - u)/(1 + u) and (1 + u)^2 structures with u = G m_a/(c^2 r_a) and "
        "the full Lorentz boost, which are exact at every order at once. "
        "pn1_g00 with the anchor closed: the missing content is "
        "purely O(G^2 m1 m2) -- APPEND interaction structure to g00, do not "
        "'set' it, or the anchor you just closed goes with it. pn2_*: the "
        "2PN interaction sector, where S = r1 + r2 + r12 and the tensor "
        "channels n12n12, n1n2, n1n12 carry the nonlinear structure. Note that "
        "a residual can RISE when you add a correct term, because the missing "
        "terms it no longer cancels against are larger -- so trust the GATE "
        "flags and the sector split, not small score moves. Prefer fewer, "
        "simpler channels: a baroque expression is a fit, and `generalises` is "
        "where that shows up -- a residual driven to zero on the graded grid "
        "while that gate blows up means the grid was tuned, not the physics."
    )
    meta_guidance = (
        "Focus on which resummation structures are closing gates and which "
        "scalars the interaction sector is provably built from -- whether the "
        "S-based structures outperform products of one-body potentials, and "
        "whether any family has closed a coefficient at two PN orders at once "
        "rather than one at a time. Read `gauge_frontier` as the honest measure "
        "of that: every other gate can in principle be closed by writing the "
        "known 2PN metric out, and that one cannot -- a transcription measures "
        "~1.0 there, so a family that drives it DOWN has found structure the "
        "truncated 2PN metric does not contain, even if its graded residuals "
        "are no better. Say which structural choice moved it. Two readings to "
        "refuse: `gauge_frontier: null` means the family has not closed the "
        "anchor yet and the number is not being reported, NOT that it did well; "
        "and a low value on a family that is missing whole sectors would be "
        "emptiness rather than structure, which is why it is not reported "
        "there."
    )
    compute_guidance = (
        "Measure a family's REACHABLE RANGE before betting rounds on it: scan a "
        "channel's leading coefficient over a decade (e.g. set g00 to the same "
        "expression with the interaction prefactor at -10, -3, -1, 1, 3, 10) "
        "and read off how far the failing residual actually moves -- a "
        "structure whose whole range falls short is DEAD whatever its rationale "
        "says. Check the PAIRED coefficient in the same scan: a term that fixes "
        "pn1_g00 while pushing pn2_g00 the wrong way is a fit, not a "
        "resummation. `radius_ok = False` in a scan row means that expression "
        "has a pole inside the extraction contour -- the row is not a physics "
        "result."
    )

    diversity_axes = [
        "SUPERPOSED EXACT ONE-BODY FIELDS: each body contributes its full "
        "boosted harmonic-Schwarzschild field, resummed and exact in both "
        "G m_a/(c^2 r_a) and v_a/c, with the interaction sector added as a "
        "separate correction. The anchor-first bet.",
        "KERR-SCHILD SUPERPOSITION: g = eta + sum_a 2 H_a l^a_mu l^a_nu with a "
        "single scalar profile H_a per body and a null vector l^a. The channels "
        "of one body are then LOCKED together by that one profile rather than "
        "chosen independently -- a strong structural constraint, and the form "
        "in which superposed-black-hole data is usually written.",
        "CONFORMALLY FLAT / PUNCTURE FORM: g_ij = psi^4 d_ij with a puncture "
        "conformal factor psi = 1 + sum_a G m_a/(2 c^2 r_a), and a lapse-like "
        "closed form for g_00. The Brill-Lindquist family used for head-on "
        "initial data -- find out exactly which PN order it first misses.",
        "S-RESUMMED INTERACTION SECTOR: the one-body sector kept simple and the "
        "whole bet placed on the interaction channels, built ONLY from "
        "S = r1 + r2 + r12 and r12 -- the variable the nonlinear two-body "
        "Poisson integrals actually close on.",
        "POTENTIAL FORM: propose closed forms for the harmonic-gauge potentials "
        "instead of the components, i.e. g_00 = -1 + 2V/c^2 - 2V^2/c^4 + ... "
        "with a resummed V, a vector potential V_i in the g_0i channels and a "
        "tensor potential in the g_ij channels -- the structure the field "
        "equations are written in, with the nonlinearity carried by powers of V.",
        "EXPONENTIAL / PRODUCT RESUMMATION: g_00 built as a product or "
        "exponential of one-body factors (e.g. -exp(-2U/c^2) forms, or a "
        "product over bodies of the exact one-body g_00) rather than a sum -- "
        "the isotropic-coordinate and Weyl-solution idiom, tested against a "
        "harmonic-gauge target.",
        "MINIMAL DESCRIPTION LENGTH: the SHORTEST closed form that could carry "
        "both PN orders -- fewest channels, simplest rational structure, no "
        "resummation that is not doing work. A simplicity bet, not a coverage "
        "bet.",
    ]

    download_topics = [
        "post-Newtonian metric two point masses harmonic coordinates 2PN",
        "head-on collision black holes numerical relativity initial data",
        "superposed Kerr-Schild binary black hole initial data",
        "Brill-Lindquist puncture conformally flat binary initial data",
        "near zone metric compact binary post-Newtonian potentials",
        "post-Newtonian initial data numerical relativity binary black hole",
    ]
    retrieval_query = (
        "closed-form analytic metric binary black hole head-on collision "
        "post-Newtonian expansion harmonic coordinates superposed initial data"
    )
    retriever_mission = (
        "a search for new closed-form analytic expressions for the metric of "
        "two black holes colliding head-on from rest, graded by whether their "
        "1/c expansion reproduces the known 1PN and 2PN post-Newtonian metric."
    )

    # ── Task & constants ─────────────────────────────────────────────────────

    def default_constants(self) -> dict:
        return {k: (list(v) if isinstance(v, list) else v)
                for k, v in DEFAULT_CONSTANTS.items()}

    def task(self, constants: dict) -> str:
        return (
            "Find a CLOSED-FORM ANALYTIC EXPRESSION for the metric of two "
            "nonspinning black holes released from rest at separation "
            f"r0 = {constants['r_release']} M and falling head-on along the z "
            "axis in the centre-of-mass frame, in harmonic coordinates, such "
            "that its expansion in eps = 1/c reproduces the KNOWN "
            "post-Newtonian metric coefficient by coefficient: at 1PN "
            "(eps^4 of g_00, eps^3 of g_0i, eps^2 of g_ij) and at 2PN (eps^6 "
            "of g_00, eps^5 of g_0i, eps^4 of g_ij), on top of the Newtonian "
            "eps^2 of g_00, to a relative tolerance of "
            f"{constants['tol_1pn']} at 1PN and {constants['tol_2pn']} at 2PN. "
            "It is graded at separations "
            f"{constants['separations']} M along the infall, at mass ratios "
            f"{constants['mass_ratios']} and at six near-zone field points, "
            "with the one-body sector graded separately as an anchor, and "
            "re-checked on a HELD-OUT sample -- another mass ratio, other "
            "separations, other field points, none of them disclosed. The "
            "structural choices -- which resummation, which channels carry it, "
            "what the interaction sector is built from -- are yours; the "
            "expansion-and-compare pipeline is the ground truth."
        )

    def seed_specs(self, constants: dict) -> list[dict]:
        from .seeds import seed_specs
        return seed_specs()

    # ── Structured-output plumbing ───────────────────────────────────────────

    def spec_from_proposal(self, p: MetricProposal) -> dict | None:
        spec, dropped = clamp_spec(parse_channel_block(p.channels))
        for name, why in dropped.items():
            print(f"[clamp] channel {name} dropped ({why[:160]})")
        if not spec:
            return None
        # The drop rides on the rationale because that is the field every view of
        # a hypothesis carries (brief, eval_summary), and a channel that vanished
        # at birth is exactly what the agent evolving this later needs to know:
        # printing it to the console told nobody who could act on it, so the same
        # channel was proposed and lost round after round.
        rationale = p.rationale
        if dropped:
            rationale = (f"{rationale} [NOTE: the channels "
                         f"{sorted(dropped)} did not survive parsing and are "
                         f"ZERO in this hypothesis: "
                         + "; ".join(f"{n}: {w[:120]}"
                                     for n, w in dropped.items()) + "]")
        return {"family": p.family or "metric", "spec": spec,
                "rationale": rationale}

    def moves_doc(self) -> str:
        out = [f"- {name}: {meaning}" for name, meaning in CHANNEL_MEANING.items()]
        out.append("")
        out.append("Every channel above carries a CLOSED-FORM expression for the "
                   "BODY-1 half of the metric; the 1 <-> 2 image is added by the "
                   "evaluator. 'set' (or 'include') REPLACES a channel, with "
                   f"value = {_DSL_DOC}. 'append' ADDS your value as a further "
                   "term to what the channel already holds, so use it whenever "
                   "the existing expression is to be kept -- adding an "
                   "interaction block on top of a one-body sector is an "
                   "'append', not a 'set', and 'set' would silently discard "
                   "everything you did not retype. 'exclude' drops the channel, "
                   "which sets it to zero.")
        out.append("")
        out.append("The alphabet: " + "; ".join(
            f"{name} = {meaning}" for name, meaning in SCALAR_MEANING.items()))
        out.append(f"Functions: {sorted(FUNCTIONS)}. An expression that does not "
                   "parse, uses a symbol outside the alphabet or exceeds the node "
                   "cap is DROPPED rather than applied.")
        return "\n".join(out)

    def apply_moves(self, hyp: dict, edits: list, constants: dict) -> dict:
        spec = dict(hyp["spec"])
        # What the clamp refused, reported back under "dropped" so the evolution
        # agent is told its move did not land. Advisory: the spec is still the
        # clamped one, so a wild edit degrades instead of crashing, as before.
        refused: dict[str, str] = {}
        for e in edits:
            target = str(e.target).strip()
            if target not in CHANNELS:
                continue
            op = str(e.op).strip().lower()
            value = str(e.value).strip()
            if op == "exclude":
                spec.pop(target, None)
            elif not value:
                # Reachable only when the model sent no payload under any of the
                # accepted aliases. Silently skipping it costs an evolution slot
                # with no trace anywhere; report it like any other refused move.
                print(f"[clamp] edit to {target} carried no expression; "
                      "channel left unchanged")
                refused[target] = ("edit carried no expression, channel "
                                   "unchanged: put it in `value`")
                continue
            elif op in ("append", "add") and spec.get(target):
                # Every frontier move has this shape: an O(G^2 m1 m2) block goes
                # ON TOP OF a one-body sector that has to survive intact. `set`
                # cannot express it -- it would need the agent to retype the
                # whole channel, and the exact anchor's g00 is 621 characters.
                candidate = f"({spec[target]}) + ({value})"
                try:
                    parse_channel(candidate)
                except ValueError as exc:
                    # Reject the append rather than let clamp_spec drop the
                    # whole channel: a too-long addition to g00 would otherwise
                    # delete the anchor along with it.
                    print(f"[clamp] append to {target} rejected ({str(exc)[:120]}); "
                          "channel left unchanged")
                    refused[target] = f"append rejected, channel unchanged: {exc}"
                else:
                    spec[target] = candidate
            else:
                spec[target] = value
        clamped, dropped = clamp_spec(spec)
        for name, why in dropped.items():
            print(f"[clamp] channel {name} dropped ({why[:160]})")
        refused.update({name: f"channel dropped, now ZERO: {why}"
                        for name, why in dropped.items()})
        return {"spec": clamped, "dropped": refused} if refused else {"spec": clamped}

    # ── Deterministic ground truth ───────────────────────────────────────────

    def probe(self, spec: dict, constants: dict) -> tuple[bool, str]:
        s = spec.get("spec") or {}
        if not s:
            return False, "empty metric: no channel carries an expression"
        if "g00" not in s:
            return False, ("no expression for 'g00': the metric has no Newtonian "
                           "limit, so nothing can be graded against it")
        for name, text in s.items():
            if name not in CHANNELS:
                return False, f"unknown channel {name!r}"
            try:
                parse_channel(text)
            except ValueError as exc:
                return False, f"channel {name}: {exc}"
        ops = spec_ops(s)
        if ops > MAX_OPS_TOTAL:
            return False, f"metric too long ({ops} > {MAX_OPS_TOTAL} DSL nodes)"
        return True, ""

    def evaluate(self, hyp: dict, constants: dict) -> dict:
        return evaluate_ansatz(hyp["spec"], constants)

    def fingerprint(self, hyp: dict) -> np.ndarray | None:
        """Two ansaetze whose 1/c expansions agree realise the same metric,
        however differently the closed forms are written. ALL orders enter, not
        only the graded ones: two resummations that agree through 2PN but differ
        beyond it are different hypotheses, and the deliverable here is the
        closed form."""
        return fingerprint_of(hyp.get("evaluation") or {})

    def admissible(self, hyp: dict) -> bool:
        """An expression that is not finite on the sample, or whose 1/c series
        depends on the extraction contour (a pole or branch cut in the way), is
        not a metric -- no refinement of it is worth a round (ranking tier 2).
        These live in `checks` rather than `gates` precisely BECAUSE this tier
        enforces them; counting them again would add a constant to every ranked
        hypothesis's gate total."""
        ev = hyp.get("evaluation") or {}
        checks = ev.get("checks") or {}
        return bool(ev.get("ok")) and checks.get("finite", False) \
            and checks.get("radius_ok", False)

    def is_reference(self, hyp: dict) -> bool:
        from .seeds import REFERENCE_FAMILIES
        return hyp.get("origin") == "seed" and hyp.get("family") in REFERENCE_FAMILIES

    def integrity_gates(self) -> frozenset[str]:
        """`gauge_one_body` -- the one gate the score does not carry, and the
        only one it is safe to rank ahead of it.

        The test is the gate's signature. It thresholds
        H^mu = d_nu[sqrt(-g) g^{mu nu}], computed from the ansatz ALONE: the
        field equations the metric either solves or does not. No reference
        coefficient enters, and it appears nowhere in the score (ansatz.py's
        score block, and the note where `gauge_weight` used to sit in
        reference.CONSTANTS).

        Every other gate is a threshold on a residual the score already carries
        continuously, order by order: newtonian, ORDER_1PN_GATES and
        ORDER_2PN_GATES threshold exactly the residuals the ladder is tiered on.
        Counting those alongside a score tiered on them is a double count: it
        ranks an ansatz with a worse open order first on extra m2 = 0 anchor
        gates (ansatz.py, self-test 9).

        Not in this set, deliberately: `one_body_3pn`, `one_body_4pn` and
        `generalises`. They are the gates that cost a transcription something,
        but they are anti-fit by being OUT OF SAMPLE rather than structural, and
        they stay in the score's anti-transcription block where they apply a
        gradient at every tier.
        """
        from .ansatz import GAUGE_GATE
        return frozenset({GAUGE_GATE})

    # ── Prompt views & reporting ─────────────────────────────────────────────

    def _rank_row(self, ev: dict) -> list:
        """The ranking key as the agents are shown it, split the way
        ranking.match_key orders on it (see integrity_gates)."""
        gates = ev.get("gates") or {}
        integrity = self.integrity_gates()
        return [sum(1 for g in integrity if not gates.get(g, True)),
                ev.get("score"),
                sum(1 for g, ok in gates.items() if g not in integrity and not ok)]

    # A resummed channel is long -- the exact one-body anchor's g00 is 621
    # characters and its V_v1 is 768 -- so the pool view previews them, while
    # the ONE hypothesis an agent is editing is shown whole. Truncating that one
    # too is what makes the anchor unimprovable: `set` replaces a channel, so an
    # agent that has seen 35% of its parent's g00 cannot rewrite it without
    # destroying the eight gates the anchor holds.
    CHANNEL_PREVIEW = 220        # pool/competitor views
    CHANNEL_FULL = 4000          # the hypothesis being edited

    @classmethod
    def _channels_view(cls, spec: dict, limit: int | None = None) -> dict:
        limit = cls.CHANNEL_PREVIEW if limit is None else limit
        return {name: (text if len(text) <= limit else text[:limit] + " ...")
                for name, text in (spec or {}).items()}

    def brief(self, hyp: dict) -> dict:
        ev = hyp.get("evaluation") or {}
        return {
            # The RANKING KEY first (ranking.match_key orders on it), and in its
            # own order: an open `gauge_one_body` outranks everything and cannot
            # be bought back with coefficient gates, the score -- lexicographic
            # in PN order, and now carrying the frontier gradient -- decides
            # among ansaetze clean on it, and the
            # remaining gates only break ties among equal scores, being the
            # score's own residuals thresholded.
            "rank_key_integrity_missed_then_score_then_gates":
                self._rank_row(ev),
            "family": hyp.get("family"),
            "channels": self._channels_view(hyp.get("spec")),
            "score": ev.get("score"),
            "gates": ev.get("gates"),
            "checks": ev.get("checks"),
            # fraction of each graded coefficient still wrong
            "residuals": ev.get("residuals"),
            # |H^mu| past the graded orders, in units of the truncated 2PN
            # reference's own violation: 1.0 = no structure beyond eps^6.
            # `null` = the anchor is not closed, so the number would be
            # measuring emptiness rather than structure and is withheld.
            "gauge_frontier": ev.get("gauge_frontier"),
            "n_ops": ev.get("n_ops"),
            "rationale": hyp.get("rationale"),
        }

    def eval_summary(self, hyp: dict) -> dict:
        """The detailed view: core.agents uses it for the ONE hypothesis an
        agent is editing, so the channels come through in full."""
        ev = hyp.get("evaluation") or {}
        return {**self.brief(hyp),
                "channels": self._channels_view(hyp.get("spec"),
                                                limit=self.CHANNEL_FULL),
                "radius_gap": ev.get("radius_gap"),
                "ok": ev.get("ok"), "error": ev.get("error")}

    def scan_view(self, evaluation: dict) -> dict:
        """Scan-table row: small enough that a 10-point scan fits in one tool
        result, detailed enough to read a sensitivity off it.

        The key leads, in its own order (see integrity_gates): integrity_missed,
        then the score, then the rest of the gates. A row that drops the score by
        a PN tier beats a row that closes two gates in an order above the open
        one, and a row that breaks a gauge identity loses to both whatever it
        scores."""
        ev = evaluation or {}
        gates = ev.get("gates") or {}
        res = ev.get("residuals") or {}
        if not ev.get("ok"):
            return {"error": (ev.get("error") or "evaluation failed")[:200]}
        integrity = self.integrity_gates()
        row = self._rank_row(ev)
        return {"integrity_missed": row[0],
                "score": row[1],
                "other_gates_missed": row[2],
                "integrity_failed": [g for g in integrity if not gates.get(g, True)],
                "gates_missed": [g for g, ok in gates.items() if not ok],
                "residuals": {g: res.get(g) for g in GATE_NAMES},
                "gauge_frontier": ev.get("gauge_frontier"),
                "radius_ok": (ev.get("checks") or {}).get("radius_ok")}

    def board_line(self, hyp: dict) -> str:
        ev = hyp.get("evaluation") or {}
        gates = ev.get("gates") or {}
        chk = ev.get("checks") or {}
        return (f"{hyp.get('family', '?'):26s} origin={hyp.get('origin', '?'):10s} "
                f"channels={len(hyp.get('spec') or {}):2d}/{len(CHANNELS)} "
                f"ops={ev.get('n_ops', '?'):>4} "
                f"score={ev.get('score')} "
                f"gates={sum(gates.values())}/{len(gates) or 1} "
                f"checks={sum(chk.values())}/{len(chk) or 1} "
                f"passed={ev.get('passed')}")

    def report_champion(self, hyp: dict) -> str:
        ev = hyp.get("evaluation") or {}
        spec = hyp.get("spec") or {}
        res = ev.get("residuals") or {}
        gates = ev.get("gates") or {}
        lines = ["Closed-form metric (body-1 half; the 1 <-> 2 image is added "
                 "by the evaluator):"]
        for name in CHANNELS:
            if name in spec:
                lines.append(f"  {name:10s} {spec[name]}")
        lines.append("")
        lines.append("Rediscovery of the known PN metric "
                     "(residual = fraction of that coefficient still wrong):")
        for gate in GATE_NAMES:
            flag = "PASS" if gates.get(gate) else "open"
            lines.append(f"  {gate:14s} {flag:4s}  residual = {res.get(gate)}")
        lines.append("")
        lines.append(f"gauge_frontier = {ev.get('gauge_frontier')} "
                     f"(raw {ev.get('gauge_frontier_raw')}; |H^mu| at "
                     "eps^6/eps^7 on the two-body configurations, relative to "
                     "the truncated 2PN reference's own violation. Transcribing "
                     "the known 2PN interaction sector measures ~1.0; the gate "
                     "is below 0.8, and is withheld -- reported as None -- "
                     "until newtonian, one_body_1pn and gauge_one_body pass, "
                     "since an empty metric has a small H^mu for free. It is "
                     "also scored continuously, as the fraction of the bare "
                     "anchor's 4.754 still standing; None is charged in full)")
        lines.append(f"checks={ev.get('checks')}  radius_gap={ev.get('radius_gap')}  "
                     f"n_ops={ev.get('n_ops')}  score={ev.get('score')}")
        lines.append("Reference: Blanchet, Faye & Ponsot, PRD 58, 124002 (1998), "
                     "eq. (7.2), even (conservative) sector.")
        return "\n".join(lines)

    def discovery_note(self) -> str:
        return ("closed form reproduces the KNOWN 1PN and 2PN harmonic-gauge "
                "metric of the head-on binary at every graded coefficient, "
                "including the O(G^2 m1 m2) and O(G^3 m1^2 m2) interaction "
                "sector no seed touches -- verify it holds at a separation and "
                "a mass ratio outside the graded sample, check the expression "
                "is not a reparametrisation of the reference expansion itself "
                "(the held-out one-body orders and gauge_one_body are the "
                "automated form of that check in the ANCHOR, gauge_frontier is "
                "the automated form of it on the two-body INTERACTION sector "
                "where a transcription measures ~1.0 -- and a passing "
                "gauge_frontier is the claim that the closed form carries "
                "structure past 2PN, which deserves an independent "
                "re-derivation before it is believed), "
                "and record the resummation structure as the ablation datum")
