"""
The algebraic turbulence-closure problem as a Problem plugin (core/problem.py).

A hypothesis is a CONSTITUTIVE CLOSURE for the Reynolds-stress anisotropy: three
scalar functions g1, g2, g3 of the local invariants, multiplying the three Pope
basis tensors a parallel shear flow can distinguish (turb/closure.py). The
deterministic pipeline is the ground truth -- turb/channel.py grades every
closure a-priori against the Lee & Moser (2015) channel DNS and a-posteriori
through the mean momentum equation, and no agent ever grades correctness.

The search has an anchor/frontier split. The log-layer shear anisotropy is
reproduced by a linear eddy-viscosity model with one constant, and is graded by
its own gate; everything else -- the Reynolds-number damping the velocity
profile needs, and the normal-stress structure a linear model cannot produce at
all -- is the frontier, and no seed touches it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from pydantic import (AliasChoices, BaseModel, Field, field_validator,
                      model_validator)

from ..core.problem import Problem
from .channel import (GATE_NAMES, TOL_ISOTROPY, TOL_LOGLAW, TOL_NORMAL_BUF,
                      TOL_NORMAL_LOG, TOL_SHEAR_ALL, TOL_SHEAR_LOG,
                      evaluate_closure, fingerprint)
from .closure import (CHANNEL_MEANING, CHANNELS, FUNCTIONS, MAX_OPS_PER_CHANNEL,
                      MAX_OPS_TOTAL, VARIABLE_MEANING, VARIABLES, clamp_spec,
                      parse_channel, spec_ops)
from .dns import HELD_OUT_CASES, NORMAL_MIN_YP, TRAIN_CASES

_CHANNEL_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*(.+?)\s*$")

_DSL_DOC = (
    f"a closed-form expression in the variables {list(VARIABLES)}, combined with "
    f"+ - * / ** and the functions {sorted(FUNCTIONS)}. Plain numbers only (no "
    f"symbols outside that alphabet -- in particular there is NO wall distance "
    f"and no Reynolds number of the flow: a closure that could read the geometry "
    f"would be a curve fit of this one flow rather than a constitutive relation). "
    f"At most {MAX_OPS_PER_CHANNEL} expression nodes per channel and "
    f"{MAX_OPS_TOTAL} in total. Write '0' for a channel you want to leave out."
)


def _as_block(v) -> str:
    """Coerce a proposed channel value to a plain expression string. Models emit
    mappings and single-element lists often enough that dropping them would make
    an empty closure the silent outcome of a format slip."""
    if isinstance(v, dict):
        for key in ("expr", "expression", "value"):
            if key in v:
                return str(v[key])
        return "0"
    if isinstance(v, (list, tuple)):
        return str(v[0]) if len(v) == 1 else "0"
    return "0" if v is None else str(v)


def _lift_nested(data, keys) -> dict:
    """Lift a payload the model wrapped in a sub-object back to the top level.

    Models copy the shape they are SHOWN, not the shape the schema asks for:
    brief() renders a hypothesis as {"family": ..., "closure": {g1, g2, g3}},
    and gpt-oss:120b then emitted exactly that against the flat proposal schema
    (1 of 5 probes; the first end-to-end round lost BOTH generation slots to it
    and went barren). Pydantic reported it as "g1 field required", which reads
    like a model that ignored the instruction rather than one that followed the
    example. Unwrapping costs nothing and the requiredness of g1/g2/g3 --
    load-bearing, see below -- is untouched: a payload with no channels
    anywhere still fails."""
    if not isinstance(data, dict) or any(k in data for k in keys):
        return data
    for wrapper in ("closure", "spec", "channels", "coefficients"):
        inner = data.get(wrapper)
        if isinstance(inner, dict) and any(k in inner for k in keys):
            return {**{k: v for k, v in data.items() if k != wrapper}, **inner}
    return data


class ClosureProposal(BaseModel):
    family: str = Field(description="short label for this closure family")
    # g1/g2/g3 carry NO default on purpose. A pydantic default removes the field
    # from the tool schema's `required` list, and models then routinely omit it
    # -- which here would silently mean "this channel is zero" and produce inert
    # proposals that look like deliberate choices in the logs.
    g1: str = Field(
        description="REQUIRED. Coefficient of T1 = s, the eddy-viscosity "
                    "direction: it sets b12 and hence the turbulent shear stress "
                    "-u'v', and it is the ONLY channel the mean velocity profile "
                    f"can see. {_DSL_DOC}")
    g2: str = Field(
        description="REQUIRED. Coefficient of T2 = s*w - w*s, a traceless "
                    "diagonal ~ diag(-1,+1,0)*sigma^2/2: it moves b11 against "
                    f"b22 and leaves b33 alone. {_DSL_DOC}")
    g3: str = Field(
        description="REQUIRED. Coefficient of T3 = s^2 - tr(s^2)I/3, a traceless "
                    "diagonal ~ diag(1,1,-2)*sigma^2/12: it separates the "
                    f"spanwise component b33 from b11 and b22. {_DSL_DOC}")
    rationale: str = Field(description="one line: the constitutive bet this closure makes")

    @model_validator(mode="before")
    @classmethod
    def _lift(cls, data):
        return _lift_nested(data, CHANNELS)

    @field_validator("g1", "g2", "g3", mode="before")
    @classmethod
    def _expr(cls, v):
        return _as_block(v)


class ClosureEdit(BaseModel):
    # validation_alias: smaller models regularly emit "param"/"name"/"channel".
    # "gate"/"expression" are not hypothetical here -- gpt-oss:120b emitted
    # {"gate": "g1", "expression": ...} on 3 of 3 evolve probes, which pydantic
    # rejected wholesale, so every evolution slot in a campaign would be lost.
    # The vocabulary is the prompt's own: the primer talks about gates, and the
    # DSL doc calls the payload an expression.
    target: str = Field(
        description=f"the channel to change, one of {list(CHANNELS)}",
        validation_alias=AliasChoices("target", "param", "name", "channel",
                                      "gate", "key"),
    )
    value: str = Field(
        description=f"the new expression for that channel. {_DSL_DOC}",
        validation_alias=AliasChoices("value", "expression", "expr", "new_value"),
    )

    @field_validator("value", mode="before")
    @classmethod
    def _expr(cls, v):
        return _as_block(v)


class ClosureEdits(BaseModel):
    rationale: str = Field(description="one line: which gate this edit targets and how")
    edits: list[ClosureEdit] = Field(
        description="the channel replacements to apply to the parent closure")

    @model_validator(mode="before")
    @classmethod
    def _flatten(cls, data):
        """Undo the same wrapping one level down: the whole edit set arriving as
        the first element of `edits` (observed once as
        {"edits": [{"edits": [...], "rationale": ...}]}) is a shape pydantic
        rejects entirely, losing every edit rather than one."""
        if isinstance(data, dict):
            items = data.get("edits")
            if (isinstance(items, list) and len(items) == 1
                    and isinstance(items[0], dict) and isinstance(items[0].get("edits"), list)):
                return {**data, "edits": items[0]["edits"],
                        "rationale": data.get("rationale") or items[0].get("rationale", "")}
        return data


class TurbulenceClosureProblem(Problem):
    name = "turb_channel"
    proposal_model = ClosureProposal
    edits_model = ClosureEdits
    corpus_dir = Path(__file__).resolve().parent / "corpus"
    # Two closures whose predicted anisotropy agrees to this on every station are
    # the same closure however differently they are written.
    fingerprint_rtol = 1e-4

    system_primer = f"""You are one agent in an automated "AI co-scientist" searching for an ALGEBRAIC \
CONSTITUTIVE CLOSURE for the Reynolds stresses of wall-bounded turbulence. A hypothesis here IS a closure: three \
scalar functions multiplying a fixed, complete tensor basis.

HYPOTHESIS SPACE. For an incompressible turbulence whose anisotropy depends on the local normalised mean-velocity \
gradient, the Cayley-Hamilton theorem gives a finite and COMPLETE representation (Pope, JFM 72, 331 (1975)): \
b_ij = sum_n g_n T^(n)_ij, where b_ij = <u_i u_j>/(2k) - delta_ij/3, and T^(n) are built from s = (k/eps)S and \
w = (k/eps)W. The basis is fixed physics and is NOT yours to choose; the functions g_n ARE the hypothesis.

In a PARALLEL SHEAR FLOW the ten-tensor basis collapses: with a = sigma/2 one has s^2 = a^2 diag(1,1,0) and \
w^2 = -s^2, so T4 = -T3, T5 = T10 = 0, T6 ~ T1, T7 = T8 ~ T2, T9 ~ T3, and of the five invariants only one \
survives (lambda_2 = -lambda_1, lambda_3 = lambda_4 = 0, lambda_5 = -lambda_1^2/2). THREE independent directions \
remain, and they are the three you propose:
{chr(10).join(f'  {c} -- {CHANNEL_MEANING[c]}' for c in CHANNELS)}
Your functions may depend on exactly two local, frame-indifferent scalars:
{chr(10).join(f'  {v} -- {VARIABLE_MEANING[v]}' for v in VARIABLES)}
Wall distance is NOT available, by design: a closure allowed to read the geometry is a curve fit of this flow, \
not a constitutive relation. There is no other knob — no regulator, no free index — the closure is everything.

THE DATA AND THE TWO MEASUREMENTS (deterministic; you never grade correctness). The reference is the Lee & Moser \
(2015) turbulent-channel DNS at Re_tau = {', '.join(str(r) for r in TRAIN_CASES)}, in wall units.
  A-PRIORI: your g_n are evaluated at the DNS (sigma, Re_t) of each station and the anisotropy they predict is \
compared with the measured one, component by component and sector by sector.
  A-POSTERIORI: your closure is put back into the exact channel momentum identity dU+/dy+ + (-u'v'+) = 1 - y/delta, \
which with -u'v'+ = -g1 k (k/eps) dU/dy gives one scalar equation per station for the velocity gradient; the \
integrated profile U+(y+) is compared with the DNS. k and eps are taken FROZEN from the DNS, so what is graded is \
the constitutive relation alone and not a transport model wrapped around it.

THE DEGENERACY THAT WILL MISLEAD YOU IF YOU LET IT. The velocity profile depends on your closure ONLY through g1 \
— b11, b22 and b33 do not appear in the momentum equation at all. So `loglaw` says NOTHING about the normal \
sector, and g2/g3 can be arbitrarily wrong while it passes. Symmetrically, the a-priori map is SQUARE: three basis \
directions against three independent measured components, so at any single station some (g1,g2,g3) reproduces the \
DNS exactly and a flexible enough expression can chase the whole profile. A-priori agreement is therefore \
reachable by fitting and certifies nothing on its own. What is not reachable by fitting: staying realizable off \
the data, vanishing at zero shear, holding across Reynolds numbers, and doing all of it with few terms.

GATES (you are ranked on how many you MISS; tolerances are absolute RMS on the dimensionless b components).
  ANCHOR   shear_log ({TOL_SHEAR_LOG}) -- b12 in the log layer. One constant coefficient suffices here; what that \
constant is, is for the data to tell you, and the textbook value is not it.
  FRONTIER shear_all ({TOL_SHEAR_ALL}) -- b12 over EVERY station including the near-wall region, where a single \
constant is badly wrong.
  FRONTIER loglaw ({TOL_LOGLAW}, in wall units of U+) -- the a-posteriori profile. A constant coefficient scores \
~7 here because it overpredicts the eddy viscosity several-fold through the buffer layer. It is a loose gate on \
purpose: the exact DNS eddy viscosity pushed through the same solve reaches 0.017, but the best closure \
expressible in these two variables floors near 2.3, because across Reynolds numbers (sigma, Re_t) fixes the \
required g1 only to about 20%. Do not read a pass as a good velocity profile; read it as "carries the \
Reynolds-number dependence".
  FRONTIER normal_log ({TOL_NORMAL_LOG}) and normal_buffer ({TOL_NORMAL_BUF}) -- b11 and b22. A closure with \
g2 = g3 = 0 predicts zero normal anisotropy, which the DNS refutes at every station, so these cannot be cleared \
without real T2/T3 content. What the measured anisotropy IS, is for the residuals to tell you -- they are reported \
per sector every round. Constant coefficients are not enough for either sector, and the two sectors want DIFFERENT \
values, so one pair cannot serve both.
  STRUCTURE realizable_offdata -- the predicted Reynolds stress must be physically possible (b + I/3 positive \
semi-definite) across a (sigma, Re_t) box extending beyond the data, not merely on the stations. \
isotropy ({TOL_ISOTROPY}) -- b must vanish as sigma -> 0: with no mean shear there is no preferred direction. \
parsimony -- the node budget.
CHECKS (required, shown, but NOT counted): finite, solve_ok (a closure implying a negative eddy viscosity has no \
physical channel solution at all), realizable_data.

NOT GRADED, and worth knowing why: the normal-stress gates start at y+ = {NORMAL_MIN_YP}. Below it the DNS is \
already at the two-component wall limit (b22 = -1/3 at y+ = 1) while sigma is only ~0.5, and since T2 and T3 both \
scale as sigma^2, matching it would need coefficients diverging like 1/sigma^2 — which contradicts `isotropy` \
outright. That is a real limitation of LOCAL algebraic closures (wall blocking is a nonlocal pressure effect), not \
something to try to defeat.

HELD OUT: Re_tau = {HELD_OUT_CASES[0]} is evaluated and reported beside your training residuals but is NEVER \
scored and never gated. Passing every gate and extrapolating in Reynolds number are separate claims, and the \
report keeps them separate.

SCORE. score = (gates missed) + r/(1+r), so it is lexicographic: no amount of residual polish overtakes a closure \
that clears one more gate, and within a tier the normalised residual r — which includes a complexity term — orders \
the pool. r is the mean of log2(1 + x) over each gate quantity x measured in units of its own tolerance, so a \
sector at its tolerance contributes 1 and a sector far outside it cannot swamp the others: improving ANY failing \
sector moves the score, not just the worst one. Lower is better."""

    generate_guidance = (
        "Propose ONE NEW closure with a genuine constitutive bet, writing it "
        "into the g1, g2 and g3 FIELDS as expressions — not into the rationale. "
        "All three are required; write '0' for a channel you deliberately leave "
        "empty, and be aware that g2 = g3 = 0 is the claim that the normal "
        "stresses are isotropic, which the data refutes. Differ from the pool "
        "STRUCTURALLY: which invariant a channel depends on and how, whether a "
        "coefficient saturates or grows, whether the three channels share a "
        "functional shape or not. A numerical coefficient is PART of the bet, "
        "not exempt from it — but walking one in small steps toward a target is "
        "TUNING and is not a proposal; changing the FORM is. The deliverable is "
        "a SHORT closure that clears gates in more than one sector at once, "
        "because that is what a fit does not do."
    )
    reflect_guidance = (
        "Judge the CLOSURE, not the residual. Ask whether a passing gate is "
        "earned or incidental: `loglaw` is blind to g2 and g3, so a closure "
        "passing it has demonstrated nothing about the normal sector; and "
        "because the a-priori map is square, low anisotropy error is reachable "
        "by fitting and is not evidence of structure. Ask whether the closure "
        "would still be sensible outside the data — at zero shear, at large "
        "shear, at a Reynolds number not in the training set. Flag closures "
        "that merely re-tune a coefficient of an existing family, and closures "
        "whose complexity is not buying a gate. "
        "Put what survives editing in strengths and what an edit must fix in "
        "weaknesses; reserve concern='fatal' for a defect no edit to this "
        "closure could repair."
    )
    evolve_guidance = (
        "Target the dominant failing gate. shear_log: g1 in the log layer is "
        "wrong — this one is reachable with a single constant, so if it fails "
        "the constant is simply misplaced. shear_all or loglaw failing while "
        "shear_log passes: the closure is right where the shear is moderate and "
        "wrong near the wall, which is a statement about dependence on the "
        "invariants, not about the constant. normal_log or normal_buffer: g2 "
        "and g3 carry these and nothing else does; note the two sectors want "
        "different values, so a constant pair cannot clear both. "
        "realizable_offdata: some component leaves the physically possible range "
        "somewhere in the box — a coefficient that keeps growing with the "
        "invariant is the usual cause. isotropy: the closure predicts "
        "anisotropy at zero shear, which usually means a term that does not "
        "vanish with sigma. Prefer fewer terms: complexity is scored, and a "
        "baroque closure is a fit."
    )
    meta_guidance = (
        "Focus on which functional structures are closing gates in more than "
        "one sector at once, and which are trading one gate for another. Note "
        "when the pool is re-tuning coefficients within a single family rather "
        "than testing different dependence on the invariants."
    )
    compute_guidance = (
        "Measure before betting. Scan a coefficient over one or two decades and "
        "read which gates move and which do not: a quantity no gate responds to "
        "is not part of the hypothesis. Check a candidate at the EDGES — very "
        "small sigma, very large sigma, a Reynolds number outside the training "
        "set — because that is where realizability and extrapolation fail, and "
        "the training residual will not warn you."
    )

    # One disjoint SEARCH BEHAVIOUR per generation slot. These partition HOW a
    # slot searches, never WHAT the closure should look like: an axis naming the
    # damping variable or the sign of a coefficient would be the answer wearing a
    # diversity brief, and the pool would converge on it indistinguishably from
    # having found it.
    diversity_axes = [
        "MINIMALITY: the SHORTEST closure you believe could still clear more "
        "than one sector — fewest channels populated, fewest nodes each. If it "
        "is too weak the evaluation will say so; propose the floor, not a safe "
        "margin above it.",
        "SATURATION: the LARGEST structure the node budget admits — spend it on "
        "breadth across the three channels rather than holding it in reserve, "
        "so the round learns where the budget actually binds.",
        "DEFAULT DISPLACEMENT: identify a quantity every closure in the pool "
        "carries at the same value because it was inherited rather than argued "
        "for, and place it somewhere else in the admissible range, far enough "
        "that the evaluation can resolve the difference.",
        "RECOMBINATION: take the defining structural choices of TWO different "
        "families in the pool and put them in one closure. Prefer a pair that "
        "has never co-occurred, including retired families: a choice can be "
        "wrong alone and load-bearing in combination.",
        "INVERSION: take a structural choice the pool treats as settled — a "
        "sign, a saturating denominator, a channel left at zero, a shared "
        "functional shape — and propose its opposite, letting the evaluation "
        "price it rather than arguing it out in the rationale.",
    ]

    def commitments(self, hyp: dict) -> list[tuple[str, str]]:
        """This closure's structural choices, at two granularities per channel:
        the exact expression, and which invariants it depends on with the
        numbers stripped. Both are needed — a pool can agree on a coefficient
        nobody chose, and a pool that varies coefficients freely can still agree
        that g1 depends on sigma alone. A channel left at zero is itself a
        commitment (the claim that its tensor direction carries no physics), and
        an easy one for a whole pool to hold without noticing.

        This is a projection of the spec, not a judgement about it."""
        spec = hyp.get("spec") or {}
        out = []
        for ch in CHANNELS:
            expr = str(spec.get(ch, "0")).strip()
            if expr in ("", "0"):
                out.append((ch, f"{ch} = 0 (this tensor direction carries no physics)"))
                continue
            out.append((ch, f"{ch} <- {expr}"))
            parsed, _ = parse_channel(expr)
            used = (sorted(s.name for s in parsed.free_symbols)
                    if parsed is not None else [])
            out.append((ch, f"{ch} depends on {used or ['no invariant (constant)']}"))
        return out

    # ── Literature surface ───────────────────────────────────────────────────

    download_topics = [
        "nonlinear eddy viscosity model Reynolds stress anisotropy tensor basis",
        "explicit algebraic Reynolds stress model turbulence closure",
        "realizability constraints turbulence models Reynolds stress",
        "low Reynolds number k-epsilon damping function near wall turbulence",
        "data-driven turbulence closure machine learning Reynolds stress",
        "direct numerical simulation turbulent channel flow budgets anisotropy",
    ]
    retrieval_query = (
        "algebraic Reynolds stress closure anisotropy tensor integrity basis "
        "realizability near-wall damping turbulent channel flow"
    )
    retriever_mission = (
        "a search for an algebraic constitutive closure for the Reynolds-stress "
        "anisotropy of wall-bounded turbulence, graded against channel-flow DNS "
        "both a-priori and through the mean momentum equation."
    )

    # ── Task & constants ─────────────────────────────────────────────────────

    def default_constants(self) -> dict:
        # `tol` is a MULTIPLIER on every gate tolerance, not a tolerance itself:
        # the gates measure six heterogeneous quantities (anisotropy components,
        # wall units of velocity, an eigenvalue), so a single scalar bound would
        # be meaningless. 1.0 = the calibrated tolerances in channel.py.
        return {"tol": 1.0}

    def task(self, constants: dict) -> str:
        return (
            "Find an algebraic constitutive closure b_ij = g1*T1 + g2*T2 + g3*T3 "
            "for the Reynolds-stress anisotropy of turbulent channel flow, with "
            f"g1, g2, g3 functions of {list(VARIABLES)} only. It is graded "
            "against the Lee & Moser (2015) DNS at Re_tau = "
            f"{', '.join(str(r) for r in TRAIN_CASES)}, both a-priori (the "
            "anisotropy components, by sector) and a-posteriori (the velocity "
            "profile from the mean momentum equation), plus structural gates for "
            "realizability, the zero-shear isotropy limit and parsimony. "
            f"Re_tau = {HELD_OUT_CASES[0]} is held out and reported but never "
            f"scored. Gates: {list(GATE_NAMES)}."
        )

    def seed_specs(self, constants: dict) -> list[dict]:
        from .seeds import seed_specs
        return seed_specs()

    # ── Structured-output plumbing ───────────────────────────────────────────

    def spec_from_proposal(self, p: ClosureProposal) -> dict | None:
        spec, notes = clamp_spec({c: getattr(p, c, "0") for c in CHANNELS})
        for note in notes:
            print(f"[clamp] {note}")
        if all(spec[c] in ("", "0") for c in CHANNELS):
            return None          # a closure with no content at all is not a proposal
        return {"family": (p.family or "unnamed").strip()[:40],
                "spec": spec,
                "rationale": (p.rationale or "").strip()}

    def moves_doc(self) -> str:
        lines = [f"{c}: replace the expression for {CHANNEL_MEANING[c]}"
                 for c in CHANNELS]
        lines.append(f"each expression is {_DSL_DOC}")
        return "\n".join(lines)

    def apply_moves(self, hyp: dict, edits: list, constants: dict) -> dict:
        spec = dict(hyp.get("spec") or {})
        for e in edits or []:
            target = str(getattr(e, "target", "")).strip()
            if target in CHANNELS:
                spec[target] = _as_block(getattr(e, "value", "0"))
        clean, notes = clamp_spec(spec)
        for note in notes:
            print(f"[clamp] {note}")
        return {"spec": clean}

    # ── Deterministic ground truth ───────────────────────────────────────────

    def probe(self, spec: dict, constants: dict) -> tuple[bool, str]:
        """Cheap validity: every channel must parse, and the closure must produce
        a finite anisotropy on a small sample of the data range."""
        from .closure import anisotropy, compile_spec
        fns, err = compile_spec(spec)
        if fns is None:
            return False, err
        sig = np.geomspace(0.5, 18.0, 8)
        ret = np.geomspace(0.1, 2000.0, 8)
        if anisotropy(fns, sig, ret) is None:
            return False, "closure is non-finite on the data range"
        return True, ""

    def evaluate(self, hyp: dict, constants: dict) -> dict:
        return evaluate_closure(hyp["spec"], constants)

    def fingerprint(self, hyp: dict) -> np.ndarray | None:
        """Two closures predicting the same anisotropy on every training station
        realise the same physics however differently they are written. The
        prediction is the right invariant here, not the expression text: the DSL
        has many spellings of one function."""
        return fingerprint(hyp.get("spec") or {})

    def admissible(self, hyp: dict) -> bool:
        """A closure whose evaluation is not meaningful at all — non-finite, or
        with no physical solution of the channel momentum equation — is not
        admissible physics (ranking tier 2), and no knob-tweak should be spent
        on it. These live in `checks` rather than `gates` precisely because this
        tier enforces them; counting them again would add a constant to every
        ranked hypothesis.

        `realizable_data` is deliberately NOT part of this test, though it is
        reported. Realizability is already a gate, and demoting on it as well
        would double-penalise — but more importantly it would demote the anchor:
        the channel reaches sigma = 18.2 near the wall, where b12 = -C_mu
        sigma/2 leaves the admissible range for ANY constant above ~0.055, so a
        plain linear eddy-viscosity model is unrealizable on the data by
        construction. That is a true and well-known statement about the
        Boussinesq hypothesis, not a reason to refuse to reason about it."""
        ev = hyp.get("evaluation") or {}
        c = {**(ev.get("gates") or {}), **(ev.get("checks") or {})}
        return bool(ev.get("ok")) and c.get("finite", False) and c.get("solve_ok", False)

    def is_reference(self, hyp: dict) -> bool:
        from .seeds import REFERENCE_FAMILIES
        return hyp.get("origin") == "seed" and hyp.get("family") in REFERENCE_FAMILIES

    # ── Prompt views & reporting ─────────────────────────────────────────────

    def brief(self, hyp: dict) -> dict:
        ev = hyp.get("evaluation") or {}
        spec = hyp.get("spec") or {}
        res = ev.get("residuals") or {}
        return {
            "family": hyp.get("family"),
            "closure": {c: spec.get(c, "0") for c in CHANNELS},
            "score": ev.get("score"),
            "gates_missed": [g for g, ok in (ev.get("gates") or {}).items() if not ok],
            "residuals": {k: (round(v, 5) if isinstance(v, float) and np.isfinite(v)
                              else v) for k, v in res.items()},
        }

    def eval_summary(self, hyp: dict) -> dict:
        """The reflect/evolve view: the brief plus the checks. It carries NO
        held-out information.

        Labelling such a number "never scored" would not be enough. This view
        reaches the reflect and evolve agents (core/agents.py), critiques
        propagate into the generation prompt, and the agents pick the edits — so
        anything visible here is selected on, label or no label. The moment that
        happens Re_tau = 5200 stops being a measurement of transfer and becomes a
        fourth training case.

        The held-out case is still computed every evaluation, stored in the
        round JSON, and is the DISCOVERY bar (`is_discovery`) — it is simply not
        on any path an agent can read."""
        out = self.brief(hyp)
        ev = hyp.get("evaluation") or {}
        out["checks"] = ev.get("checks") or {}
        if ev.get("notes"):
            out["notes"] = ev["notes"]
        worst = ev.get("realizability_worst")
        if worst and not (ev.get("gates") or {}).get("realizable_offdata", True):
            out["realizability_worst_point"] = worst
        return out

    def scan_view(self, evaluation: dict) -> dict:
        """Scan-table row: the ranking key first, then the per-gate residuals.

        The default row (core/problem.py) carries only the gate COUNT and the
        score, and `compute_guidance` asks the agent to scan a coefficient and
        read which gates move — which that row cannot answer: a gate far from
        its tolerance is invisible until it flips, and the aggregate score
        averages six quantities, so a scan that halves `normal_log` while
        loosening `loglaw` looks flat. The residuals are what makes a scan a
        measurement rather than a pass/fail table."""
        ev = evaluation or {}
        if not ev.get("ok"):
            return {"error": (ev.get("error") or "evaluation failed")[:200]}
        gates = ev.get("gates") or {}
        res = ev.get("residuals") or {}
        checks = ev.get("checks") or {}
        return {
            "missed_gates": sum(1 for ok in gates.values() if not ok),
            "score": ev.get("score"),
            "gates_missed": [g for g, ok in gates.items() if not ok],
            "residuals": {k: (round(v, 5) if isinstance(v, float) and np.isfinite(v)
                              else v)
                          for k, v in res.items() if k != "multi_root_stations"},
            "solve_ok": checks.get("solve_ok"),
            "passed": ev.get("passed"),
        }

    def _transfer(self, ev: dict) -> str:
        """`transfer=<n>/8@<Re_tau>` — the same eight gates re-applied at the
        held-out Reynolds number, which the score deliberately excludes. Console
        and report surfaces only; never a prompt view (see `eval_summary`)."""
        held_gates = ev.get("held_out_gates") or {}
        if not held_gates:
            return ""
        gates = ev.get("gates") or {}
        # The Re-independent gates carry over unchanged; only the five data
        # gates are re-tested against the held-out case.
        fixed = sum(bool(gates.get(g)) for g in
                    ("isotropy", "realizable_offdata", "parsimony"))
        return " ".join(f"transfer={fixed + sum(hg.values())}/{len(gates) or 8}@{r}"
                        for r, hg in held_gates.items())

    def board_line(self, hyp: dict) -> str:
        ev = hyp.get("evaluation") or {}
        gates = ev.get("gates") or {}
        res = ev.get("residuals") or {}
        score = ev.get("score")
        return (f"{str(hyp.get('family', '?')):24s} origin={str(hyp.get('origin', '?')):10s} "
                f"score={score if score is None else round(score, 4)} "
                f"gates={sum(gates.values())}/{len(gates) or 1} "
                f"ops={res.get('ops')} passed={ev.get('passed')} "
                f"{self._transfer(ev)}".rstrip())

    def is_discovery(self, hyp: dict) -> bool:
        """A discovery must clear every gate on the TRAINING Reynolds numbers
        AND clear the same gates at the held-out one.

        `discovery_note()` has always told the agents that passing every gate is
        necessary rather than sufficient and that the held-out Reynolds number is
        the check that matters; this is that sentence made load-bearing. It is
        deliberately not part of the score: putting Re_tau = 5200 in the ranking
        would let the pool optimise it and destroy the only unbiased signal the
        campaign has, and Lee & Moser has no further Reynolds number to spend.
        Measured 2026-08-18, the two bars are far apart — 8/8 on training buys
        6/8 at 5200 for a coefficient fit and 7/8 for `SOLVABILITY_WITNESS`, and
        the two rank in OPPOSITE orders (the fit wins on training score, 0.433 vs
        0.465, and loses on transfer). Nothing has cleared this bar yet."""
        return bool((hyp.get("evaluation") or {}).get("transfers"))

    def champion_note(self, hyp: dict) -> str:
        return self._transfer(hyp.get("evaluation") or {})

    def report_champion(self, hyp: dict) -> str:
        ev = hyp.get("evaluation") or {}
        spec = hyp.get("spec") or {}
        res = ev.get("residuals") or {}
        gates = ev.get("gates") or {}
        lines = ["closure:"]
        lines += [f"    {c} = {spec.get(c, '0')}" for c in CHANNELS]
        lines.append(f"  nodes: {spec_ops(spec)}/{MAX_OPS_TOTAL}")
        lines.append("  gates: " + ", ".join(
            f"{g}={'pass' if ok else 'MISS'}" for g, ok in gates.items()))
        lines.append("  residuals (training, Re_tau="
                     f"{', '.join(str(r) for r in TRAIN_CASES)}):")
        for k, v in res.items():
            lines.append(f"    {k}: {v if not isinstance(v, float) else round(v, 5)}")
        held = ev.get("held_out") or {}
        held_gates = ev.get("held_out_gates") or {}
        for r, d in held.items():
            hg = held_gates.get(r) or {}
            lines.append(f"  HELD OUT Re_tau={r} (never scored, never shown to the "
                         "agents; this is the discovery bar):")
            for k, v in d.items():
                mark = "" if k not in hg else ("  pass" if hg[k] else "  MISS")
                lines.append(
                    f"    {k}: {v if not isinstance(v, float) else round(v, 5)}{mark}")
        if held_gates:
            lines.append(f"  {self._transfer(ev)}   "
                         f"discovery={'YES' if self.is_discovery(hyp) else 'no'} "
                         "(all gates on training AND at the held-out Re_tau)")
        return "\n".join(lines)

    def discovery_note(self) -> str:
        return ("candidate closure — clearing every gate is necessary, not "
                "sufficient. Before any claim: check the HELD-OUT Reynolds "
                "number (the gates never saw it), check that the normal-stress "
                "gates were not passed while `loglaw` carried the score (the "
                "velocity profile is blind to g2 and g3), and check that the "
                "closure is doing structural work rather than interpolating — "
                "the a-priori map is square, so agreement alone is cheap.")
