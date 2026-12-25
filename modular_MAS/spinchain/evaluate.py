"""
The deterministic grader for the spin-chain problem: one hypothesis (a symbolic
family of two-site densities) in, gates + score out. No agent grades anything.

THE SPEC
    {"dim": "2" | "3" | "any",
     "h": "<operator expression>",                  (operators.py)
     "constraints": {"p": "<scalar expr>", ...},    solved-form restrictions
     "solve": false | true}                          ansatz mode (solver.py)

WHAT IS MEASURED, per graded dimension d and at SAMPLE_POINTS random real
parameter values (seeded by the spec text, so an evaluation is reproducible):
    res      the Reshetikhin residual minimised over the two-site correction g
    q3       the three-site part of the boosted charge (non-triviality)
and once, at the primary dimension (3 unless the hypothesis is d = 2 only):
    moduli   gauge-inequivalent parameters (integrability.moduli)
    symmetry the one-site symmetry algebra, and whether it contains a full torus
    match    the catalogued family it is gauge-equivalent to, if any (gauge.py)
"any" families are graded at d = 2 (when the expression is regular there) and
d = 3, and evaluated at d = 4 as a HELD-OUT check that is never scored and never
shown to the agents -- the way turb holds out Re_tau = 5200. A family claimed
for general d must still be integrable at a dimension nothing was tuned on.

GATES (frontier mode)
    integrable  res < TOL_RESIDUAL at every sample point of every graded d
    nontrivial  q3 > TOL_NONTRIVIAL everywhere (commuting densities pass the
                integrability test vacuously)
    family      moduli >= 1: a genuine family, not an isolated point. This is
                what separates the deliverable from the numerical null, which
                finds points on the variety and nothing else
    novel       not gauge-equivalent to any catalogued family and not in a
                completely classified sector. Always false at d = 2 (classified,
                DLPR19 + CdL23) and for d = 3 densities with a full U(1)^2 torus
                (the 15-vertex class, classified, DPP20)
    parsimony   expression size within PARSIMONY_NODES
BENCHMARK mode (constants["mode"] = "benchmark"): d = 2 only, no `novel` gate.
The benchmark is measured over the whole campaign by coverage.py -- how many of
the catalogued d = 2 classes were rediscovered -- not by any single champion.

SCORE = (gates missed) + r/(1+r): lexicographic in the gate count, with r the
mean of the per-gate distances (log residual, 1/(1+moduli), node fraction), so a
non-integrable hypothesis is still ranked by how close it is to the variety.
"""

from __future__ import annotations

import json
import zlib

import numpy as np

from .catalogue import BY_ID, generic_moduli
from .gauge import match
from .integrability import (TOL_NONTRIVIAL, TOL_RESIDUAL, full_torus, jordan_defect, moduli, normalise,
                            reshetikhin, spectral_invariants, symmetry_algebra, in_span)
from .operators import (MAX_NODES, MAX_PARAMS, _spin, atoms_used, canonical_text,
                        compile_operator, node_count, parameters, parse_operator,
                        parse_scalar, substitute_constraints, uses_units)

SAMPLE_POINTS = 3
NOVELTY_POINTS = 2
HELD_OUT_D = 4
HELD_OUT_POINTS = 2
PARSIMONY_NODES = 90
DIMS = ("2", "3", "any")
GATES_FRONTIER = ("integrable", "nontrivial", "family", "novel", "parsimony")
GATES_BENCHMARK = ("integrable", "nontrivial", "family", "parsimony")
FINGERPRINT_LEN = 20


# ── spec hygiene ─────────────────────────────────────────────────────────────

def _dim(v) -> str:
    s = str(v if v is not None else "3").strip().lower().strip("'\"")
    s = {"general": "any", "all": "any", "d": "any", "n": "any"}.get(s, s)
    return s if s in DIMS else "3"


def clamp_spec(spec: dict, mode: str = "frontier") -> tuple[dict | None, list[str]]:
    """Coerce a proposed spec into canonical form. Returns (spec, notes); spec is
    None when h itself is unusable (the caller decides whether to keep a parent)."""
    notes = []
    dim = _dim(spec.get("dim"))
    if mode == "benchmark" and dim != "2":
        notes.append(f"dim {dim!r} -> '2' (benchmark mode is d = 2 only)")
        dim = "2"
    expr, err = parse_operator(spec.get("h", ""))
    if expr is None:
        return None, notes + [f"h: {err}"]
    if dim == "any" and uses_units(expr):
        return None, notes + ["h: matrix units E/e1/e2 are dimension-specific; "
                              "a dim='any' family must use the d-generic atoms"]
    cons = {}
    for k, v in (spec.get("constraints") or {}).items():
        val, cerr = parse_scalar(v)
        if val is None:
            notes.append(f"constraint {k}: dropped ({cerr})")
            continue
        cons[str(k).strip()] = canonical_text(val)
    fam, err = substitute_constraints(expr, cons)
    if fam is None:
        notes.append(f"constraints dropped ({err})")
        cons, fam = {}, expr
    if len(parameters(fam)) > MAX_PARAMS:
        return None, notes + [f"h: {len(parameters(fam))} free parameters > {MAX_PARAMS}"]
    solve = bool(spec.get("solve")) and str(spec.get("solve")).lower() not in ("false", "0", "no")
    return {"dim": dim, "h": canonical_text(expr), "constraints": cons, "solve": solve}, notes


def family_expr(spec: dict):
    expr, err = parse_operator(spec["h"])
    if expr is None:
        return None, err
    return substitute_constraints(expr, spec.get("constraints") or {})


def graded_dims(dim: str) -> list[int]:
    return {"2": [2], "3": [3], "any": [2, 3]}[dim]


def primary_dim(dim: str) -> int:
    return 2 if dim == "2" else 3


# ── sampling ─────────────────────────────────────────────────────────────────

def _rng(spec: dict, salt: str = "") -> np.random.Generator:
    key = json.dumps({k: spec.get(k) for k in ("dim", "h", "constraints")}, sort_keys=True)
    return np.random.default_rng(zlib.crc32((key + salt).encode()))


def sample_points(fn, n: int, rng, k: int) -> list[np.ndarray]:
    """k parameter points where h is finite and not a multiple of the identity.
    Real values of magnitude 0.4-1.6 with random signs: an identity holding on an
    open set of real points holds identically, and real points keep catalogue
    matching and the solver in the real domain."""
    pts, tries = [], 0
    while len(pts) < k and tries < 20 * k:
        tries += 1
        x = rng.uniform(0.4, 1.6, size=n) * rng.choice([-1, 1], size=n)
        h = fn(x)
        if np.all(np.isfinite(h)) and normalise(h) is not None:
            pts.append(x)
    return pts


def _symmetry_view(h: np.ndarray, d: int) -> dict:
    sym = symmetry_algebra(h, d)
    sx, sy, sz, _, _ = _spin(d)
    return {"dim_sym": int(sym.shape[1]) - 1,          # excluding the identity
            "full_torus": bool(full_torus(sym, d)),
            "conserves_sz": bool(in_span(sz.reshape(-1), sym)),
            "su2_invariant": bool(all(in_span(s.reshape(-1), sym) for s in (sx, sy, sz))),
            "hermitian": bool(np.allclose(h, h.conj().T, atol=1e-10 * max(1, np.abs(h).max())))}


# ── the evaluation ───────────────────────────────────────────────────────────

_CACHE: dict[str, dict] = {}


def evaluate_spec(spec_in: dict, constants: dict) -> dict:
    mode = constants.get("mode", "frontier")
    key = json.dumps({"spec": spec_in, "c": constants}, sort_keys=True, default=str)
    if key in _CACHE:
        return json.loads(json.dumps(_CACHE[key]))
    out = _evaluate(spec_in, constants, mode)
    _CACHE[key] = out
    return json.loads(json.dumps(out))


def _fail(msg: str) -> dict:
    return {"ok": False, "error": msg, "score": 1e9, "passed": False, "gates": {}}


def _evaluate(spec_in: dict, constants: dict, mode: str) -> dict:
    spec, notes = clamp_spec(spec_in, mode)
    if spec is None:
        return _fail("; ".join(notes))
    tol_mult = float(constants.get("tol", 1.0))
    tol_res = TOL_RESIDUAL * tol_mult
    result: dict = {"notes": notes}

    if spec["solve"]:
        from .solver import solve_ansatz
        expr, err = family_expr(spec)
        if expr is None:
            return _fail(err)
        d0 = primary_dim(spec["dim"])
        sol = solve_ansatz(expr, parameters(expr), d0,
                           budget_s=float(constants.get("solver_budget_s", 60)))
        result["solver"] = sol
        if sol.get("status") == "family":
            spec = {**spec, "constraints": {**spec["constraints"], **sol["constraints"]},
                    "solve": False}
            result["spec_optimized"] = spec
            notes.append(f"solver: integrable sub-family found, constraints "
                         f"{sol['constraints']} adopted")
        else:
            notes.append(f"solver: {sol.get('note', sol.get('status'))}")
            spec = {**spec, "solve": False}        # grade the ansatz as written

    expr, err = family_expr(spec)
    if expr is None:
        return _fail(err)
    params = parameters(expr)
    ops = node_count(parse_operator(spec["h"])[0])
    gates_names = GATES_BENCHMARK if mode == "benchmark" else GATES_FRONTIER
    dims = graded_dims(spec["dim"])
    d0 = primary_dim(spec["dim"])
    rng = _rng(spec)

    per_d, fns, pts_by_d = {}, {}, {}
    for d in dims:
        try:
            fn = compile_operator(expr, d, params)
        except Exception as exc:                    # noqa: BLE001
            if spec["dim"] == "any" and d == 2:
                notes.append(f"d=2 skipped ({exc})")
                continue
            return _fail(f"d={d}: {exc}")
        pts = sample_points(fn, len(params), rng, SAMPLE_POINTS)
        if not pts:
            if spec["dim"] == "any" and d == 2:
                notes.append("d=2 skipped (h singular or trivial at every sample point)")
                continue
            return _fail(f"d={d}: h is non-finite or a multiple of the identity at every sample point")
        rs = [reshetikhin(fn(x), d) for x in pts]
        per_d[d] = {"res": max(r["res"] for r in rs), "q3": min(r["q3"] for r in rs),
                    "res_g0": max(r["res_g0"] for r in rs)}
        fns[d], pts_by_d[d] = fn, pts
    if d0 not in per_d:
        return _fail(f"d={d0} could not be evaluated")

    res_max = max(v["res"] for v in per_d.values())
    q3_min = min(v["q3"] for v in per_d.values())
    integrable = bool(res_max < tol_res)
    nontrivial = bool(q3_min > TOL_NONTRIVIAL)
    h0 = fns[d0](pts_by_d[d0][0])
    mod = moduli(fns[d0], pts_by_d[d0][0], d0) if params else 0
    sym = _symmetry_view(h0, d0)

    # ── novelty ──────────────────────────────────────────────────────────────
    match_view = {"status": "not computed (not an integrable non-trivial family)"}
    novel = False
    if integrable and nontrivial:
        if d0 == 3 and sym["full_torus"]:
            sector = "d=3 U(1)^2-symmetric (15-vertex): completely classified (DPP20 and refs)"
            # labelling only -- this sector is never novel -- so a shorter search
            hits = [match(fns[d0](x), d0, budget_s=float(constants.get("match_budget_s", 45)) / 3,
                          min_moduli=mod) for x in pts_by_d[d0][:1]]
        else:
            sector = ("d=2: completely classified (DLPR19, CdL23)" if d0 == 2
                      else "d=3 without a full U(1)^2 torus: partially classified")
            # Two points only where the match DECIDES something (novelty at d = 3);
            # at d = 2 it is a label for an already-classified class.
            k = 1 if d0 == 2 else NOVELTY_POINTS
            hits = [match(fns[d0](x), d0, budget_s=float(constants.get("match_budget_s", 45)),
                          min_moduli=mod) for x in pts_by_d[d0][:k]]
        cids = [h.get("cid") for h in hits]
        timeouts = any(h.get("timeout") for h in hits)
        if all(cids):
            # A forward match says the sample points lie in class K; it does not
            # say the family covers K (XXX lies in DLPR class 6 at a2 = 0).
            # coverage.py decides that by the reverse containment test.
            match_view = {"status": "known", "class": cids[0],
                          "class_moduli": generic_moduli(cids[0])}
        elif not any(cids):
            match_view = {"status": "unmatched", "search_timeout": timeouts}
            novel = not (d0 == 2 or (d0 == 3 and sym["full_torus"]))
        else:
            match_view = {"status": "inconclusive (matched at some sample points only)",
                          "class": next(c for c in cids if c)}
        result["catalogue_name"] = BY_ID[match_view["class"]].name if match_view.get("class") else None
        result["catalogue_ref"] = BY_ID[match_view["class"]].ref if match_view.get("class") else None
        result["sector"] = sector
    gates = {"integrable": integrable, "nontrivial": nontrivial, "family": bool(mod >= 1),
             "novel": bool(novel), "parsimony": bool(ops <= PARSIMONY_NODES)}
    gates = {g: gates[g] for g in gates_names}

    # ── held-out d = 4 ───────────────────────────────────────────────────────
    if spec["dim"] == "any" and integrable and nontrivial:
        try:
            fn4 = compile_operator(expr, HELD_OUT_D, params)
            pts4 = sample_points(fn4, len(params), _rng(spec, "held-out"), HELD_OUT_POINTS)
            rs4 = [reshetikhin(fn4(x), HELD_OUT_D) for x in pts4]
            ho = {"res": max(r["res"] for r in rs4), "q3": min(r["q3"] for r in rs4)}
            result["held_out"] = {str(HELD_OUT_D): ho}
            result["held_out_gates"] = {"integrable": bool(ho["res"] < tol_res),
                                        "nontrivial": bool(ho["q3"] > TOL_NONTRIVIAL)}
        except Exception as exc:                    # noqa: BLE001
            result["held_out"] = {str(HELD_OUT_D): {"error": str(exc)[:200]}}
            result["held_out_gates"] = {"integrable": False, "nontrivial": False}

    # ── score ────────────────────────────────────────────────────────────────
    terms = [0.0 if integrable else min(1.0, (np.log10(max(res_max, 1e-16)) + 16) / 16),
             0.0 if nontrivial else 1.0,
             1.0 / (1.0 + mod),
             ops / MAX_NODES]
    if "novel" in gates:
        terms.append(0.0 if novel else 1.0)
    r = float(np.mean(terms))
    missed = sum(1 for ok in gates.values() if not ok)
    result.update({
        "ok": True, "error": "",
        "score": float(missed + r / (1 + r)),
        "passed": bool(all(gates.values())),
        "gates": gates,
        "checks": {"finite": True},
        "residuals": {"res_max": float(res_max), "q3_min": float(q3_min), "moduli": int(mod),
                      "ops": int(ops), "n_params": len(params),
                      "by_d": {str(d): {k: float(v) for k, v in x.items()} for d, x in per_d.items()}},
        "symmetry": sym,
        "match": match_view,
        "atoms": atoms_used(expr),
        "canonical": {"dim": spec["dim"], "h": canonical_text(expr), "params": params},
    })
    result["fingerprint"] = _fingerprint(result, fns[d0], len(params), d0)
    return result


def _fingerprint(ev: dict, fn, n: int, d: int) -> list[float]:
    """Matched hypotheses collapse onto (d, class, moduli): every rediscovery of
    one class in one parametrisation is one pool entry, which is what keeps the
    benchmark pool covering classes instead of re-finding XXZ. Unmatched ones
    use gauge-invariant spectral moments at a canonical parameter point."""
    out = np.zeros(FINGERPRINT_LEN)
    out[0] = d
    m = ev.get("match") or {}
    if m.get("class"):
        # (d, class, moduli, Jordan defect): DLPR class 6 and XXX are isospectral
        # and share a class label, and must not be merged
        out[1] = 1 + sorted(BY_ID).index(m["class"])
        out[2] = ev["residuals"]["moduli"]
        h = fn(0.7 + 0.13 * np.arange(n))
        out[3] = jordan_defect(h, d) if np.all(np.isfinite(h)) else 0
        return out.tolist()
    out[1] = -1
    out[2] = ev["residuals"]["moduli"]
    x = 0.7 + 0.13 * np.arange(n)
    h = fn(x)
    if np.all(np.isfinite(h)) and normalise(h) is not None:
        inv = spectral_invariants(h, d)
        out[3:3 + inv.size] = np.round(inv, 8)
    out[3 + 8] = 1.0 if ev["gates"].get("integrable") else 0.0
    out[3 + 9] = jordan_defect(h, d) if np.all(np.isfinite(h)) else 0
    return out.tolist()
