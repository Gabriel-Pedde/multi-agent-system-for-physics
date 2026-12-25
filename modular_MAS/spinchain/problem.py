"""
Integrable nearest-neighbour spin chains as a Problem plugin (core/problem.py).

A hypothesis is a SYMBOLIC FAMILY of two-site Hamiltonian densities h on
C^d (x) C^d (operators.py), claimed to give an integrable chain for every value
of its free parameters. The deterministic pipeline is the ground truth:
integrability.py tests the Reshetikhin condition [Q2, Q3] = 0 at random
parameter values, gauge.py decides gauge-equivalence to catalogued families,
and solver.py turns an ansatz into its integrable sub-family. No agent grades
correctness.

Two registered campaigns share this class:
  spinchain        FRONTIER: d = 3 (and general d, held out at d = 4). The
                   prize is a family not gauge-equivalent to anything known and
                   outside the classified U(1)^2 sector.
  spinchain_bench  BENCHMARK: d = 2, completely classified (DLPR19 + CdL23).
                   The measure is coverage -- how many of the catalogued classes
                   the campaign rediscovers (coverage.py) -- not one champion.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from ..core.problem import Problem
from .catalogue import BY_ID
from .evaluate import (GATES_BENCHMARK, GATES_FRONTIER, HELD_OUT_D, PARSIMONY_NODES,
                       clamp_spec, evaluate_spec, family_expr)
from .integrability import TOL_NONTRIVIAL, TOL_RESIDUAL
from .operators import (ATOM_MEANING, MAX_NODES, MAX_PARAMS, SCALAR_FUNCS, parameters,
                        parse_operator, parse_scalar)

_ATOM_DOC = ("Operator atoms: Id, P (swap), K (sum_ab |aa><bb|), Pg (graded swap, state d-1 "
             "fermionic), Deq Dlt Dgt (sum E_aa(x)E_bb over a=b, a<b, a>b), Xlt Xgt (sum "
             "E_ab(x)E_ba over a<b, a>b), spin-(d-1)/2 operators Sx1 Sy1 Sz1 Sp1 Sm1 on site 1 "
             "and Sx2 ... Sm2 on site 2, SS = S1.S2, Z_d clock/shift Z1 Z2 X1 X2, all-ones J1 J2, "
             "and for a FIXED d the matrix units E(i,j,k,l) = |ij><kl|, e1(a,b) = E_ab(x)1, "
             "e2(a,b) = 1(x)E_ab (0-based).")
_DSL_DOC = (f"An operator expression: * is the MATRIX product, ** an integer matrix power, "
            f"+ - and scalar multiples as usual; a bare scalar means scalar*Id. {_ATOM_DOC} "
            f"Scalars: numbers, the dimension d, the imaginary unit I, pi, and "
            f"{sorted(SCALAR_FUNCS)}. Any other lowercase name is a FREE PARAMETER "
            f"(at most {MAX_PARAMS}). At most {MAX_NODES} expression nodes "
            f"({PARSIMONY_NODES} for the parsimony gate).")


def _constraints_from_text(v) -> dict:
    """Constraints arrive as a dict, a list of 'p = expr' strings, or one string
    with ';' / ',' / newline separators. Models emit all three."""
    if isinstance(v, dict):
        return {str(k).strip(): str(x).strip() for k, x in v.items()}
    items = v if isinstance(v, (list, tuple)) else re.split(r"[;\n]|,(?![^()]*\))", str(v or ""))
    out = {}
    for it in items:
        it = str(it).strip()
        if not it:
            continue
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|:|->)\s*(.+)$", it)
        if m and "==" not in it:
            out[m.group(1)] = m.group(2).strip()
    return out


def _lift(data, keys):
    if not isinstance(data, dict) or any(k in data for k in keys):
        return data
    for wrapper in ("spec", "hypothesis", "hamiltonian", "family_spec"):
        inner = data.get(wrapper)
        if isinstance(inner, dict) and any(k in inner for k in keys):
            return {**{k: v for k, v in data.items() if k != wrapper}, **inner}
    return data


class ChainProposal(BaseModel):
    family: str = Field(description="short label for this family")
    dim: str = Field(description="REQUIRED. Local dimension: '2', '3', or 'any' (a family "
                                 "written with the d-generic atoms, valid for every d)")
    h: str = Field(description=f"REQUIRED. The two-site density h. {_DSL_DOC}")
    constraints: str = Field(
        default="",
        description="optional solved-form restrictions on the parameters, e.g. "
                    "'c = a*b; e = 2*a - 1'. Each left-hand side is eliminated.")
    solve: bool = Field(
        default=False,
        description="true = ANSATZ MODE: the parameters are unknowns and the evaluator "
                    "solves for the integrable sub-family inside h, returning it as "
                    "constraints. false = the family is claimed integrable for ALL "
                    "parameter values.")
    rationale: str = Field(description="one line: the structural bet this family makes")

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data):
        return _lift(data, ("h", "dim"))

    @field_validator("constraints", mode="before")
    @classmethod
    def _cons(cls, v):
        d = _constraints_from_text(v)
        return "; ".join(f"{k} = {x}" for k, x in d.items())

    @field_validator("dim", "h", mode="before")
    @classmethod
    def _str(cls, v):
        return "" if v is None else str(v)


class ChainEdit(BaseModel):
    target: str = Field(
        description="what to change: 'h' (replace the density), 'add' (add a term to h), "
                    "a parameter name (substitute it by a scalar expression, e.g. specialise "
                    "or reparametrise), 'constraints' (replace the constraint set), "
                    "'dim', or 'solve'",
        validation_alias=AliasChoices("target", "param", "name", "channel", "key", "field"))
    value: str = Field(
        description="the new value: an operator expression for h/add, a scalar expression "
                    "for a parameter, 'p = expr; ...' for constraints, '2'/'3'/'any' for "
                    "dim, true/false for solve",
        validation_alias=AliasChoices("value", "expression", "expr", "new_value"))

    @field_validator("value", mode="before")
    @classmethod
    def _s(cls, v):
        if isinstance(v, dict):
            return "; ".join(f"{k} = {x}" for k, x in v.items())
        return "" if v is None else str(v)


class ChainEdits(BaseModel):
    rationale: str = Field(description="one line: which gate this edit targets and how")
    edits: list[ChainEdit] = Field(description="the edits to apply to the parent family")

    @model_validator(mode="before")
    @classmethod
    def _flatten(cls, data):
        if isinstance(data, dict):
            items = data.get("edits")
            if (isinstance(items, list) and len(items) == 1 and isinstance(items[0], dict)
                    and isinstance(items[0].get("edits"), list)):
                return {**data, "edits": items[0]["edits"],
                        "rationale": data.get("rationale") or items[0].get("rationale", "")}
        return data


class SpinChainProblem(Problem):
    proposal_model = ChainProposal
    edits_model = ChainEdits
    corpus_dir = Path(__file__).resolve().parent / "corpus"
    fingerprint_rtol = 1e-6

    def __init__(self, mode: str = "frontier"):
        assert mode in ("frontier", "benchmark")
        self.mode = mode
        self.name = "spinchain_frontier" if mode == "frontier" else "spinchain_benchmark"
        self.gate_names = GATES_FRONTIER if mode == "frontier" else GATES_BENCHMARK

    # ── LLM-facing text ──────────────────────────────────────────────────────

    @property
    def system_primer(self) -> str:
        target = (
            "FRONTIER: local dimension d = 3, only partially classified. The prize is a "
            "family that is gauge-inequivalent to every known model."
            if self.mode == "frontier" else
            "BENCHMARK: local dimension d = 2, which is COMPLETELY classified. The task is to "
            "rediscover as many DISTINCT integrable classes as possible; a family "
            "gauge-equivalent to one already in the pool is a duplicate and is merged.")
        return f"""You are one agent in an automated "AI co-scientist" searching for INTEGRABLE \
NEAREST-NEIGHBOUR QUANTUM SPIN CHAINS. A hypothesis here IS a family of two-site Hamiltonian \
densities h on C^d (x) C^d, written symbolically with free parameters; the chain is \
H = Q2 = sum_n h_(n,n+1) on a periodic lattice.

{target}

THE TEST (deterministic; you never grade correctness). A regular integrable chain has a \
range-3 conserved charge generated by the boost: Q3 = sum_n [h_(n,n+1), h_(n+1,n+2)] + \
sum_n g_(n,n+1) for SOME two-site g (g is the derivative term of non-difference-form models, \
and absorbs telescoping terms). The Reshetikhin condition [Q2, Q3] = 0 is linear in g, so the \
evaluator solves for the best g and reports the residual `res`. Integrable models give \
res ~ 1e-15; the gate is res < {TOL_RESIDUAL:g} (h is made traceless and unit-norm first, so \
res is scale-free). It is checked at several RANDOM values of your parameters: a family claim \
is a claim for all of them, and one bad point fails it.

WHAT DOES NOT COUNT.
  * Trivial chains: if [h12, h23] has no genuine three-site part (commuting densities, e.g. \
anything diagonal, or one-site terms) the test passes vacuously. Gate `nontrivial` requires \
q3 > {TOL_NONTRIVIAL:g}.
  * Parameters that are gauge: local basis changes V(x)V, scale and identity shift, \
telescoping terms A(x)1 - 1(x)A, transposition and P h P, twists and fields along a symmetry. \
`moduli` counts only the parameters that survive all of these; gate `family` needs \
moduli >= 1. A five-parameter expression that is XXZ in disguise has moduli 1.
  * Known models: every integrable non-trivial family is compared with a catalogue of known \
classes by solving for the gauge map itself. A match is reported as an opaque class id \
(e.g. "C3-05"): you are told THAT it is known, not what it is called."""+ ("""
  * The classified sector: at d = 3, a density whose one-site symmetry algebra contains a \
full U(1)^2 torus (in some local basis -- the 15-vertex models) is in a completely \
classified class and never counts as new, matched or not. Genuinely new d = 3 models need \
LESS symmetry than that: a single U(1) (19-vertex type), a discrete symmetry, or none.""" if \
            self.mode == "frontier" else "") + f"""

HYPOTHESIS FORMAT. dim = '2', '3' or 'any'. h = {_DSL_DOC}
Optional constraints in solved form 'p = expr'. solve = true turns h into an ANSATZ: the \
evaluator searches for the integrable sub-variety itself (several random starts, local \
dimension, polynomial relations of degree <= 3, verified) and, when it finds one, REPLACES \
your spec by the solved family. Use it when you know the structure (a symmetry, a sparsity \
pattern) but not the couplings -- that is what it is for.

GATES (you are ranked on how many you MISS): {', '.join(self.gate_names)}.""" + ("""
'novel' = integrable, non-trivial, no catalogue match, and outside the classified sector.""" \
            if self.mode == "frontier" else "") + f"""
A dim='any' family is graded at d = 2 and 3 and also evaluated at d = {HELD_OUT_D}, which is \
never scored and never shown to you: a family claimed for general d must hold where nothing \
was tuned.

SCORE = (gates missed) + r/(1+r), lexicographic in the gate count; r averages the distances \
to each gate (log residual, 1/(1+moduli), size), so a non-integrable family is still ranked \
by how close it is to the integrable variety. Lower is better."""

    generate_guidance = (
        "Propose ONE NEW family with a structural bet, written in the dim and h fields (not "
        "in the rationale). Say what it is from the STRUCTURE: which symmetry it keeps or "
        "breaks, which states it couples, which known algebra (Temperley-Lieb, Hecke, "
        "graded/supersymmetric, q-deformation, free fermions, Hubbard-like pairing) it "
        "deforms. If you know the structure but not the couplings, set solve=true and let "
        "the evaluator find the integrable locus -- guessing couplings by hand is the slow "
        "path. Differ from the pool structurally, not by renaming or rescaling parameters: "
        "a reparametrisation is the same family and is merged."
    )
    reflect_guidance = (
        "Judge the FAMILY, not the residual. Ask whether passing `integrable` is earned or "
        "vacuous (is `nontrivial` passing too?), whether the parameters are real moduli or "
        "gauge (compare n_params with moduli), and whether a match to a known class means "
        "the proposal is a disguised textbook model. For a failing family, ask whether the "
        "structure could be integrable at all or whether only isolated points are, in which "
        "case ansatz mode (solve=true) is the right next step. Put what survives editing in "
        "strengths and what an edit must fix in weaknesses; reserve concern='fatal' for a "
        "structure no edit could make integrable."
    )
    evolve_guidance = (
        "Target the dominant failing gate. integrable: the couplings are off the variety -- "
        "switch the parent to ansatz mode (target 'solve', value 'true') rather than walking "
        "coefficients, or add the term the residual suggests is missing. nontrivial: the "
        "densities commute; add a term that does not commute with the rest. family: the "
        "parameters are gauge or absent; add a coupling that changes the model, not its "
        "frame. novel: the family is gauge-equivalent to a known class (or, at d = 3, has a "
        "full U(1)^2 torus); break a symmetry or couple states the known class does not."
    )
    meta_guidance = (
        "Track which STRUCTURES (symmetry, sparsity, algebra) have produced integrable "
        "non-trivial families, which landed on known classes, and which never got off "
        "the ground. Note when the pool is re-deriving one class in different coordinates."
    )
    compute_guidance = (
        "Measure before betting. Specialise one parameter at a time (target = the parameter "
        "name, values like '0', '1', '-1', '2*a') and watch res: an integrable sub-family "
        "shows up as res dropping to ~1e-15 on a line, a coincidence does not. try_edits "
        "with target 'solve' = 'true' runs the ansatz solver on a variant without committing."
    )

    diversity_axes = [
        "MINIMALITY: the SMALLEST density you believe is integrable and non-trivial with at "
        "least one genuine modulus -- fewest terms, fewest parameters.",
        "SYMMETRY BREAKING: take a symmetry the pool's families all have and propose a family "
        "without it (or with a smaller one), letting the evaluator price the loss.",
        "ANSATZ: pick a structure (symmetry + sparsity) nobody in the pool has tried and hand "
        "it to the solver with solve=true, with enough free couplings for it to find a locus.",
        "RECOMBINATION: combine the defining structural choices of TWO different families in "
        "the pool into one ansatz.",
        "INVERSION: take a choice the pool treats as settled (a sign, a grading, Hermiticity, "
        "which states couple) and propose its opposite.",
    ]

    def commitments(self, hyp: dict) -> list[tuple[str, str]]:
        spec = hyp.get("spec") or {}
        ev = hyp.get("evaluation") or {}
        out = [("dim", f"dim = {spec.get('dim')}")]
        expr, _ = parse_operator(spec.get("h", ""))
        if expr is not None:
            from .operators import atoms_used
            for a in atoms_used(expr):
                out.append((f"atom:{a}", f"h uses {a}"))
        sym = ev.get("symmetry") or {}
        if sym:
            out.append(("symmetry", "conserves Sz" if sym.get("conserves_sz")
                        else "does not conserve Sz"))
            out.append(("torus", "full U(1)^(d-1) torus" if sym.get("full_torus")
                        else "no full torus"))
            out.append(("hermitian", "Hermitian" if sym.get("hermitian") else "non-Hermitian"))
        for k, v in (spec.get("constraints") or {}).items():
            out.append((f"constraint:{k}", f"{k} = {v}"))
        out.append(("solve", "ansatz mode" if spec.get("solve") else "claimed family"))
        return out

    # ── literature ───────────────────────────────────────────────────────────

    download_topics = [
        "classification integrable spin chains nearest neighbour boost operator",
        "Yang-Baxter equation regular R-matrix classification Hamiltonian",
        "integrable spin-1 chain nineteen-vertex model",
        "non-difference form R-matrix integrable deformation",
        "absence of local conserved quantities non-integrability proof spin chain",
        "Temperley-Lieb Hecke algebra integrable spin chain Baxterisation",
    ]
    retrieval_query = (
        "integrable nearest-neighbour spin chain Hamiltonian Reshetikhin condition boost "
        "operator R-matrix classification three-state nineteen-vertex"
    )
    @property
    def retriever_mission(self) -> str:
        if self.mode == "benchmark":
            return ("a benchmark rediscovery of the completely classified integrable spin-1/2 "
                    "(d = 2) nearest-neighbour chains, graded by the Reshetikhin condition "
                    "with gauge-equivalence to the known classes detected.")
        return ("a search for new integrable nearest-neighbour spin-chain Hamiltonians at "
                "d = 3 and general d, graded by the Reshetikhin condition with "
                "gauge-equivalence to known classes detected.")

    # ── task & constants ─────────────────────────────────────────────────────

    def default_constants(self) -> dict:
        # `tol` multiplies the integrability residual threshold. The match and
        # solver budgets bound the wall time of one evaluation.
        return {"tol": 1.0, "mode": self.mode, "match_budget_s": 45, "solver_budget_s": 60}

    def task(self, constants: dict) -> str:
        if self.mode == "benchmark":
            return ("Find integrable nearest-neighbour spin-1/2 chains (d = 2): symbolic "
                    "families of two-site densities whose chain has a boosted Q3 commuting "
                    "with Q2. The d = 2 problem is completely classified; rediscover as "
                    "many gauge-inequivalent classes as possible. Gates: "
                    f"{list(self.gate_names)}.")
        return ("Find NEW integrable nearest-neighbour chains with a 3-dimensional local "
                "space (d = 3), or for general d: symbolic families of two-site densities "
                "whose chain has a boosted Q3 commuting with Q2, non-trivial, with at least "
                "one gauge-invariant modulus, gauge-inequivalent to every known class and "
                "outside the classified U(1)^2 sector. General-d families are also checked at "
                f"d = {HELD_OUT_D}, held out. Gates: {list(self.gate_names)}.")

    def seed_specs(self, constants: dict) -> list[dict]:
        from .seeds import benchmark_seeds, frontier_seeds
        return benchmark_seeds() if self.mode == "benchmark" else frontier_seeds()

    # ── structured-output plumbing ───────────────────────────────────────────

    def spec_from_proposal(self, p: ChainProposal) -> dict | None:
        raw = {"dim": p.dim, "h": p.h, "constraints": _constraints_from_text(p.constraints),
               "solve": bool(p.solve)}
        spec, notes = clamp_spec(raw, self.mode)
        for n in notes:
            print(f"[clamp] {n}")
        if spec is None:
            return None
        return {"family": (p.family or "unnamed").strip()[:40], "spec": spec,
                "rationale": (p.rationale or "").strip()}

    def moves_doc(self) -> str:
        return "\n".join([
            "h: replace the density. " + _DSL_DOC,
            "add: add a term to h (an operator expression)",
            "<parameter name>: substitute that parameter by a scalar expression "
            "(specialise: '0', '1'; reparametrise: '2*b'; tie: 'a**2')",
            "constraints: replace the solved-form constraint set ('p = expr; q = expr', '' clears)",
            "dim: '2', '3' or 'any'",
            "solve: 'true' (ansatz mode: the evaluator solves for the integrable locus) or 'false'",
        ])

    def apply_moves(self, hyp: dict, edits: list, constants: dict) -> dict:
        spec = dict(hyp.get("spec") or {})
        spec["constraints"] = dict(spec.get("constraints") or {})
        dropped = {}
        for e in edits or []:
            target = str(getattr(e, "target", "")).strip()
            value = str(getattr(e, "value", "")).strip()
            low = target.lower()
            if low == "h":
                if parse_operator(value)[0] is None:
                    dropped[target] = parse_operator(value)[1][:120]
                else:
                    spec["h"] = value
            elif low in ("add", "term", "add_term"):
                new = f"({spec.get('h', '0')}) + ({value})"
                if parse_operator(new)[0] is None:
                    dropped[target] = parse_operator(new)[1][:120]
                else:
                    spec["h"] = new
            elif low == "constraints":
                spec["constraints"] = _constraints_from_text(value)
            elif low == "dim":
                spec["dim"] = value
            elif low == "solve":
                spec["solve"] = value.lower() in ("true", "1", "yes", "on")
            else:
                expr, err = parse_operator(spec.get("h", ""))
                val, verr = parse_scalar(value)
                if expr is None or val is None:
                    dropped[target] = (err or verr)[:120]
                elif target not in parameters(expr):
                    dropped[target] = f"no parameter {target!r} in h (parameters: {parameters(expr)})"
                else:
                    import sympy
                    spec["h"] = str(expr.subs(sympy.Symbol(target), val))
        clean, notes = clamp_spec(spec, self.mode)
        for n in notes:
            print(f"[clamp] {n}")
        if clean is None:
            clean = dict(hyp.get("spec") or {})
            dropped["spec"] = "; ".join(notes)[:200]
        out = {"spec": clean}
        if dropped:
            out["dropped"] = dropped
        return out

    # ── deterministic ground truth ───────────────────────────────────────────

    def probe(self, spec: dict, constants: dict) -> tuple[bool, str]:
        s = spec.get("spec", spec)
        clean, notes = clamp_spec(s, self.mode)
        if clean is None:
            return False, "; ".join(notes)
        expr, err = family_expr(clean)
        if expr is None:
            return False, err
        from .evaluate import graded_dims, sample_points
        from .operators import compile_operator
        for d in graded_dims(clean["dim"]):
            try:
                fn = compile_operator(expr, d, parameters(expr))
            except Exception as exc:                # noqa: BLE001
                if clean["dim"] == "any" and d == 2:
                    continue
                return False, f"d={d}: {exc}"
            if not sample_points(fn, len(parameters(expr)), np.random.default_rng(0), 1):
                if clean["dim"] == "any" and d == 2:
                    continue
                return False, f"d={d}: h is non-finite or a multiple of the identity"
        return True, ""

    def evaluate(self, hyp: dict, constants: dict) -> dict:
        return evaluate_spec(hyp["spec"], {**self.default_constants(), **constants,
                                           "mode": self.mode})

    def fingerprint(self, hyp: dict) -> np.ndarray | None:
        fp = (hyp.get("evaluation") or {}).get("fingerprint")
        return None if fp is None else np.asarray(fp, float)

    def admissible(self, hyp: dict) -> bool:
        return bool((hyp.get("evaluation") or {}).get("ok"))

    def is_reference(self, hyp: dict) -> bool:
        return False

    # ── prompt views & reporting ─────────────────────────────────────────────

    def brief(self, hyp: dict) -> dict:
        ev = hyp.get("evaluation") or {}
        spec = hyp.get("spec") or {}
        res = ev.get("residuals") or {}
        sym = ev.get("symmetry") or {}
        m = ev.get("match") or {}
        return {
            "family": hyp.get("family"),
            "dim": spec.get("dim"), "h": spec.get("h"),
            "constraints": spec.get("constraints") or {},
            "score": ev.get("score"),
            "gates_missed": [g for g, ok in (ev.get("gates") or {}).items() if not ok],
            "res": res.get("res_max"), "q3": res.get("q3_min"),
            "moduli": res.get("moduli"), "n_params": res.get("n_params"),
            "known_class": m.get("class") or m.get("status"),
            "symmetry": {k: sym.get(k) for k in ("dim_sym", "full_torus", "conserves_sz",
                                                 "hermitian")} if sym else None,
        }

    def eval_summary(self, hyp: dict) -> dict:
        """Brief + notes + solver report. Carries NO held-out (d = 4) information and
        no catalogue names: anything visible here is selected on."""
        out = self.brief(hyp)
        ev = hyp.get("evaluation") or {}
        if ev.get("notes"):
            out["notes"] = ev["notes"]
        if ev.get("sector"):
            out["sector"] = ev["sector"]
        sol = ev.get("solver")
        if sol:
            out["solver"] = {k: sol.get(k) for k in ("status", "local_dim", "dims_found",
                                                     "relations", "constraints", "point",
                                                     "note", "best_residual") if sol.get(k) is not None}
        by_d = (ev.get("residuals") or {}).get("by_d")
        if by_d:
            out["res_by_d"] = by_d
        return out

    def scan_view(self, evaluation: dict) -> dict:
        ev = evaluation or {}
        if not ev.get("ok"):
            return {"error": (ev.get("error") or "evaluation failed")[:200]}
        gates = ev.get("gates") or {}
        res = ev.get("residuals") or {}
        m = ev.get("match") or {}
        out = {"missed_gates": sum(1 for ok in gates.values() if not ok),
               "score": ev.get("score"),
               "gates_missed": [g for g, ok in gates.items() if not ok],
               "res": res.get("res_max"), "q3": res.get("q3_min"),
               "moduli": res.get("moduli"),
               "known_class": m.get("class") or m.get("status"),
               "passed": ev.get("passed")}
        sol = ev.get("solver")
        if sol:
            out["solver"] = {k: sol.get(k) for k in ("status", "local_dim", "constraints")
                             if sol.get(k) is not None}
        return out

    def _held_out_tag(self, ev: dict) -> str:
        hg = ev.get("held_out_gates")
        if not hg:
            return ""
        return f"d{HELD_OUT_D}={'pass' if all(hg.values()) else 'FAIL'}"

    def board_line(self, hyp: dict) -> str:
        ev = hyp.get("evaluation") or {}
        gates = ev.get("gates") or {}
        res = ev.get("residuals") or {}
        score = ev.get("score")
        known = ev.get("catalogue_name") or (ev.get("match") or {}).get("status", "")
        return (f"{str(hyp.get('family', '?')):24s} origin={str(hyp.get('origin', '?')):10s} "
                f"score={score if score is None else round(score, 4)} "
                f"gates={sum(gates.values())}/{len(gates) or 1} "
                f"res={res.get('res_max', float('nan')):.1e} moduli={res.get('moduli')} "
                f"[{known}] {self._held_out_tag(ev)}".rstrip())

    def is_discovery(self, hyp: dict) -> bool:
        """Frontier only: every gate, an unmatched result that was not a matcher
        timeout, and -- for a general-d family -- the held-out d = 4 check. The
        benchmark never terminates on a discovery: its measure is coverage."""
        if self.mode != "frontier":
            return False
        ev = hyp.get("evaluation") or {}
        if not ev.get("passed"):
            return False
        m = ev.get("match") or {}
        if m.get("status") != "unmatched" or m.get("search_timeout"):
            return False
        hg = ev.get("held_out_gates")
        return hg is None or all(hg.values())

    def champion_note(self, hyp: dict) -> str:
        ev = hyp.get("evaluation") or {}
        known = ev.get("catalogue_name") or (ev.get("match") or {}).get("status", "")
        return f"[{known}] {self._held_out_tag(ev)}".strip()

    def report_champion(self, hyp: dict) -> str:
        ev = hyp.get("evaluation") or {}
        spec = hyp.get("spec") or {}
        res = ev.get("residuals") or {}
        lines = ["family:",
                 f"    dim = {spec.get('dim')}",
                 f"    h = {spec.get('h')}",
                 f"    constraints = {spec.get('constraints') or {}}",
                 "  gates: " + ", ".join(f"{g}={'pass' if ok else 'MISS'}"
                                         for g, ok in (ev.get("gates") or {}).items()),
                 f"  residual (max over sample points) = {res.get('res_max')}",
                 f"  three-site part of Q3 (min) = {res.get('q3_min')}",
                 f"  moduli = {res.get('moduli')} of {res.get('n_params')} parameters",
                 f"  symmetry = {ev.get('symmetry')}",
                 f"  sector = {ev.get('sector')}",
                 f"  catalogue match = {ev.get('match')} "
                 f"{ev.get('catalogue_name') or ''} {ev.get('catalogue_ref') or ''}".rstrip()]
        if ev.get("held_out"):
            lines.append(f"  HELD OUT d={HELD_OUT_D} (never scored, never shown): "
                         f"{ev['held_out']} -> {ev.get('held_out_gates')}")
        if ev.get("solver"):
            lines.append(f"  solver: {ev['solver']}")
        for n in ev.get("notes") or []:
            lines.append(f"  note: {n}")
        lines.append(f"  discovery={'YES' if self.is_discovery(hyp) else 'no'}")
        return "\n".join(lines)

    def discovery_note(self) -> str:
        return ("candidate new integrable family -- the gates are necessary, not sufficient. "
                "Before any claim: (1) [Q2,Q3] = 0 is the Reshetikhin condition, not "
                "integrability: construct the R-matrix (Sutherland equations, CdL23 eq. "
                "3.13-3.14) and check Yang-Baxter; (2) 'unmatched' means no gauge map to the "
                "CATALOGUE was found, and the d = 3 catalogue is partial (no Izergin-Korepin, "
                "no osp(1|2), no Idzumi-Tokihiro-Arai list beyond KMZ94, no PT-symmetric or "
                "genus-five 19-vertex models): search the literature; (3) check the family is "
                "not a d = 2 model embedded in d = 3 or a direct sum; (4) for dim='any' read "
                "the held-out d = 4 result.")
