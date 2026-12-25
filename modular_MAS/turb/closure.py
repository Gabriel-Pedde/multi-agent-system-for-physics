"""
The hypothesis space: ALGEBRAIC CONSTITUTIVE CLOSURES for the Reynolds-stress
anisotropy, written on Pope's integrity basis.

THE ANSATZ. For an incompressible turbulence whose anisotropy depends only on
the local normalised mean-velocity gradient, the Cayley-Hamilton theorem gives a
FINITE and COMPLETE tensor representation (S. B. Pope, "A more general
effective-viscosity hypothesis", J. Fluid Mech. 72, 331-340 (1975)):

    b_ij = sum_n g_n(lambda_1..lambda_5) T^(n)_ij ,   n = 1..10

with S* = (k/eps) S, W* = (k/eps) W and

    T1 = s                     T6  = w^2 s + s w^2 - (2/3) tr(s w^2) I
    T2 = s w - w s             T7  = w s w^2 - w^2 s w
    T3 = s^2 - (1/3)tr(s^2) I  T8  = s w s^2 - s^2 w s
    T4 = w^2 - (1/3)tr(w^2) I  T9  = w^2 s^2 + s^2 w^2 - (2/3) tr(s^2 w^2) I
    T5 = w s^2 - s^2 w         T10 = w s^2 w^2 - w^2 s^2 w

    lambda_1 = tr(s^2)   lambda_2 = tr(w^2)   lambda_3 = tr(s^3)
    lambda_4 = tr(w^2 s) lambda_5 = tr(w^2 s^2)

A HYPOTHESIS is the set of scalar functions g_n -- the closure itself. The basis
is fixed and complete; what is unknown, and what the campaign searches, is how
the g_n depend on the invariants.

WHAT A CHANNEL CAN ACTUALLY SEE (the load-bearing restriction). Parallel shear
flow has a single velocity gradient component, so with a = sigma/2 the tensors
degenerate almost completely. Writing P = diag(1,1,0), one has s^2 = a^2 P and
w^2 = -a^2 P = -s^2, from which (all verified numerically in
visibility_report()):

    lambda_2 = -lambda_1 ,  lambda_5 = -lambda_1^2 / 2 ,  lambda_3 = lambda_4 = 0
    T4 = -T3 ,  T6 = -2a^2 T1 ,  T7 = T8 = a^2 T2 ,  T9 = -2a^2 T3 ,  T5 = T10 = 0

So the ten-tensor basis collapses to THREE independent directions (T1, T2, T3)
and the five invariants collapse to ONE (lambda_1, equivalently the shear
parameter sigma). Offering the other seven tensors as moves would be offering
edits that are either identically zero or exact duplicates of an edit already
available -- the pool would spend rounds on them, the fingerprint would call
distinct specs identical, and the logs could not tell a discovery from a
relabelling. A direction the observables cannot see is not part of the catalog.
Hence CHANNELS = (g1, g2,
g3), and visibility_report() is the audit that keeps that honest -- re-run it
before adding any flow (a rotating channel or an APG boundary layer WOULD
resurrect T4..T10, because there S and W stop being locked together).

THE SECOND VARIABLE. Besides sigma, the closure may use the turbulence Reynolds
number Re_t = k^2/(nu eps). It is local and frame-indifferent, it is what
low-Reynolds-number damping functions actually depend on, and dns.py shows the
data DEMANDS it: the effective C_mu drifts ~40% over the Re range, so no
closure in sigma alone can track all cases. Wall distance y+ is deliberately NOT
offered -- a closure allowed to read the geometry is a curve fit of this flow,
not a constitutive relation.

DEGENERACY WARNING. Three tensor directions and three independent DNS components
(b12, b11, b22; b33 follows from the trace) make the a-priori map SQUARE: at any
single station some (g1, g2, g3) reproduces the DNS exactly, and a sufficiently
flexible expression in (sigma, Re_t) can chase the whole profile. A-priori
accuracy alone therefore certifies nothing. The defences live in channel.py and
are all four necessary: a node cap and a parsimony term, the held-out Re_tau, a
realizability check evaluated OFF the data stations, and the sigma -> 0 isotropy
limit that a fit has no reason to respect.

Run the self-test:  python -m modular_MAS.turb.closure
"""

from __future__ import annotations

import numpy as np
import sympy
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

# ── the DSL surface ──────────────────────────────────────────────────────────

# The visible basis directions (see the module docstring for the audit).
CHANNELS: tuple[str, ...] = ("g1", "g2", "g3")

CHANNEL_MEANING = {
    "g1": "coefficient of T1 = s -- the eddy-viscosity direction; sets the shear "
          "anisotropy b12 and hence -u'v'. Linear eddy-viscosity models are "
          "g1 = -C_mu with g2 = g3 = 0.",
    "g2": "coefficient of T2 = s w - w s -- traceless diagonal diag(-1,+1,0)*sigma^2/2; "
          "moves b11 against b22 and leaves b33 alone.",
    "g3": "coefficient of T3 = s^2 - (1/3)tr(s^2) I -- traceless diagonal "
          "diag(1,1,-2)*sigma^2/12; separates the spanwise component b33 from b11, b22.",
}

# Scalar arguments a closure may depend on.
VARIABLES: tuple[str, ...] = ("sig", "ret")

VARIABLE_MEANING = {
    "sig": "shear parameter sigma = (k/eps) dU/dy, the only independent invariant "
           "in parallel shear flow (lambda_1 = sigma^2/2). Ranges ~0.5 to ~15 "
           "over the DNS stations; ~3.6-4.8 in the log layer.",
    "ret": "turbulence Reynolds number Re_t = k^2/(nu eps). Ranges ~1 at the wall "
           "to ~1e3-1e4 in the outer layer, growing with Re_tau. The only route "
           "to the Reynolds-number drift of the anisotropy.",
}

FUNCTIONS = {"exp", "log", "sqrt", "tanh", "Abs"}

# Calibrated against real expressions rather than guessed (sympy's node count
# includes numeric literals, so it grows fast). Physically-motivated shapes cost
# 16-19 nodes -- a low-Re damping factor -0.09/(1+0.03 sig^2)*(1-exp(-ret/30)) is
# 19, a rational closure 18 -- while a six-monomial regression fit is 23. The cap
# sits between them. It is a ceiling on absurdity, NOT the thing that separates a
# structured closure from a fitted one: the separation at 20 vs 23 is one term
# wide, so the parsimony term in the score and the held-out Reynolds number carry
# that load (channel.py).
#
# Raised from 20 to 24 after calibration: the cheapest g1 that clears the shear,
# loglaw AND realizability gates together is a squared Re_t ramp with a shear
# limiter, -A*(ret/(ret+B))**2/(1+C*sig**2), which costs 21 nodes. A cap that
# excluded the only known passing closure would have made the benchmark
# unsolvable -- the failure mode to avoid above all others here. The cost is that
# a six-monomial fit (23 nodes) now also fits under the cap; that is accepted
# deliberately, because the cap was never the mechanism meant to catch it.
MAX_OPS_PER_CHANNEL = 24
# Three maxed-out channels would be 72; the tighter total forces a hypothesis to
# spend its complexity where it believes the physics is, rather than everywhere.
# 48 admits the known passing closure (21 + 11 + 11 = 43) with a little room.
MAX_OPS_TOTAL = 48

_TRANSFORMS = standard_transformations
_SYMBOLS = {v: sympy.Symbol(v, real=True) for v in VARIABLES}
_ALLOWED = {**_SYMBOLS, **{f: getattr(sympy, f) for f in FUNCTIONS}}


def _op_count(expr: sympy.Expr) -> int:
    """Node count of the expression tree, used for the parsimony cap."""
    return sum(1 for _ in sympy.preorder_traversal(expr))


def parse_channel(text: str) -> tuple[sympy.Expr | None, str]:
    """Parse one channel expression. Returns (expr, error); error is '' on success."""
    if text is None:
        return None, "empty"
    src = str(text).strip()
    if not src:
        return None, "empty"
    try:
        expr = parse_expr(src, local_dict=_ALLOWED, transformations=_TRANSFORMS,
                          evaluate=True)
    except Exception as exc:                      # noqa: BLE001 - any parse failure
        return None, f"parse error: {exc}"
    free = {s.name for s in expr.free_symbols}
    unknown = free - set(VARIABLES)
    if unknown:
        return None, f"unknown symbol(s) {sorted(unknown)}; alphabet is {list(VARIABLES)}"
    for fn in expr.atoms(sympy.Function):
        if fn.func.__name__ not in FUNCTIONS:
            return None, f"function {fn.func.__name__} not in {sorted(FUNCTIONS)}"
    n = _op_count(expr)
    if n > MAX_OPS_PER_CHANNEL:
        return None, f"too complex: {n} nodes > {MAX_OPS_PER_CHANNEL}"
    return expr, ""


def clamp_spec(spec: dict) -> tuple[dict, list[str]]:
    """Coerce a proposed spec into an admissible one. Unparseable or oversized
    channels are dropped to '0' rather than raising: a wild edit must degrade
    into a poorer closure, never crash the round (Problem.apply_moves contract).
    Returns (clean_spec, notes)."""
    clean, notes = {}, []
    for ch in CHANNELS:
        raw = spec.get(ch, "0")
        expr, err = parse_channel(raw)
        if expr is None:
            if str(raw).strip() not in ("", "0"):
                notes.append(f"{ch}: dropped to 0 ({err})")
            clean[ch] = "0"
        else:
            # full_prec=False: otherwise sympy renders 0.02 as
            # "0.0200000000000000" and every prompt, log line and report carries
            # the noise.
            clean[ch] = sympy.sstr(expr, full_prec=False)
    total = sum(_op_count(parse_channel(clean[c])[0]) for c in CHANNELS)
    if total > MAX_OPS_TOTAL:
        # Drop the largest channels until the budget is met, so the closure keeps
        # its cheapest structure instead of being wiped entirely.
        sizes = sorted(CHANNELS, key=lambda c: -_op_count(parse_channel(clean[c])[0]))
        for ch in sizes:
            if total <= MAX_OPS_TOTAL:
                break
            total -= _op_count(parse_channel(clean[ch])[0])
            clean[ch] = "0"
            notes.append(f"{ch}: dropped to 0 (total node budget {MAX_OPS_TOTAL} exceeded)")
    return clean, notes


def spec_ops(spec: dict) -> int:
    """Total node count of a (clean) spec -- the parsimony measure."""
    n = 0
    for ch in CHANNELS:
        expr, err = parse_channel(spec.get(ch, "0"))
        if expr is not None:
            n += _op_count(expr)
    return n


def compile_spec(spec: dict) -> tuple[dict | None, str]:
    """Compile a spec to {channel: callable(sig, ret) -> ndarray}."""
    fns = {}
    for ch in CHANNELS:
        expr, err = parse_channel(spec.get(ch, "0"))
        if expr is None:
            return None, f"{ch}: {err}"
        fns[ch] = sympy.lambdify(tuple(_SYMBOLS[v] for v in VARIABLES), expr, "numpy")
    return fns, ""


def evaluate_g(fns: dict, sig: np.ndarray, ret: np.ndarray) -> dict:
    """Evaluate the three coefficient functions on the stations, broadcasting
    constants to the station shape."""
    out = {}
    for ch in CHANNELS:
        val = fns[ch](sig, ret)
        out[ch] = np.broadcast_to(np.asarray(val, dtype=float), sig.shape).astype(float)
    return out


# ── the tensor basis ─────────────────────────────────────────────────────────

def _basis_full(s: np.ndarray, w: np.ndarray) -> list[np.ndarray]:
    """All ten Pope tensors for stacked (N,3,3) s, w. Used by the visibility
    audit; the evaluator only ever needs the first three."""
    def mm(a, b):
        return np.einsum("nij,njk->nik", a, b)

    def tr(a):
        return np.trace(a, axis1=1, axis2=2)[:, None, None]

    eye = np.eye(3)[None]
    s2, w2 = mm(s, s), mm(w, w)
    sw, ws = mm(s, w), mm(w, s)
    return [
        s,
        sw - ws,
        s2 - tr(s2) * eye / 3.0,
        w2 - tr(w2) * eye / 3.0,
        mm(w, s2) - mm(s2, w),
        mm(w2, s) + mm(s, w2) - 2.0 / 3.0 * tr(mm(s, w2)) * eye,
        mm(mm(w, s), w2) - mm(mm(w2, s), w),
        mm(mm(s, w), s2) - mm(mm(s2, w), s),
        mm(w2, s2) + mm(s2, w2) - 2.0 / 3.0 * tr(mm(s2, w2)) * eye,
        mm(mm(w, s2), w2) - mm(mm(w2, s2), w),
    ]


def visible_basis(sigma: np.ndarray) -> list[np.ndarray]:
    """T1, T2, T3 for parallel shear flow, shape (N,3,3) each.

    Written out in closed form rather than assembled from matrix products: these
    are the only three the channel can distinguish, and the closed forms are what
    the docstring and CHANNEL_MEANING quote. _self_test checks them against
    _basis_full so the two can never drift apart."""
    sig = np.asarray(sigma, dtype=float)
    n = sig.size
    a = 0.5 * sig
    t1, t2, t3 = np.zeros((n, 3, 3)), np.zeros((n, 3, 3)), np.zeros((n, 3, 3))
    t1[:, 0, 1] = t1[:, 1, 0] = a
    t2[:, 0, 0], t2[:, 1, 1] = -2.0 * a ** 2, 2.0 * a ** 2
    t3[:, 0, 0] = t3[:, 1, 1] = a ** 2 / 3.0
    t3[:, 2, 2] = -2.0 * a ** 2 / 3.0
    return [t1, t2, t3]


def anisotropy(spec_or_fns, sig: np.ndarray, ret: np.ndarray) -> np.ndarray | None:
    """The predicted anisotropy tensor b_ij, shape (N,3,3), or None if the
    closure produced non-finite values."""
    fns = spec_or_fns
    if isinstance(spec_or_fns, dict) and set(spec_or_fns) >= set(CHANNELS) \
            and isinstance(next(iter(spec_or_fns.values())), str):
        fns, err = compile_spec(spec_or_fns)
        if fns is None:
            return None
    try:
        g = evaluate_g(fns, sig, ret)
    except Exception:                             # noqa: BLE001 - domain errors
        return None
    tens = visible_basis(sig)
    b = sum(g[ch][:, None, None] * t for ch, t in zip(CHANNELS, tens))
    return b if np.isfinite(b).all() else None


def fingerprint_of(b: np.ndarray) -> np.ndarray:
    """Numerical equivalence vector: the predicted anisotropy itself, on the
    three independent components. Two specs written differently but predicting
    the same stresses ARE the same closure and must dedup together."""
    return np.concatenate([b[:, 0, 1], b[:, 0, 0], b[:, 1, 1]])


# ── self-test ────────────────────────────────────────────────────────────────

def visibility_report(verbose: bool = True) -> dict:
    """Audit which basis tensors and invariants are independent in parallel shear
    flow. Returns {"independent": [...], "zero": [...], "dependent": {...}}.

    Re-run this before adding a flow or extending the basis: the whole
    CHANNELS = (g1,g2,g3) restriction rests on its output."""
    from .dns import strain_rotation
    rng = np.random.default_rng(0)
    sig = rng.uniform(0.3, 15.0, 64)
    s, w = strain_rotation(sig)
    tens = _basis_full(s, w)

    def flat(t):
        return t.reshape(t.shape[0], -1)

    # A ratio test cannot do this: the tensors have disjoint sparsity patterns,
    # so v/u is 0/nonzero wherever u is supported and reads as "proportional with
    # factor 0". The relations also carry sigma-dependent coefficients (T6 =
    # -2a^2 T1), so they are not a plain linear span over the stations either.
    # What IS true is that at each FIXED station the ten 3x3 tensors span a small
    # subspace of the 9-dimensional matrix space, so the analysis is a rank
    # decomposition per station, required to give the same answer at every one.
    zero, dependent, independent = [], {}, []
    per_station_sets = []
    for n in range(sig.size):
        vecs = [t[n].ravel() for t in tens]
        sel, sel_idx = [], []
        zero_n = []
        for i, v in enumerate(vecs, start=1):
            if np.abs(v).max() < 1e-12 * max(1.0, np.abs(vecs[0]).max()):
                zero_n.append(i)
                continue
            trial = np.stack(sel + [v]) if sel else v[None]
            if np.linalg.matrix_rank(trial, tol=1e-10) > len(sel):
                sel.append(v)
                sel_idx.append(i)
        per_station_sets.append((tuple(sel_idx), tuple(zero_n)))
        if n == 0:
            independent, zero = list(sel_idx), list(zero_n)
            amat = np.stack(sel, axis=1)                    # (9, r)
            for i, v in enumerate(vecs, start=1):
                if i in sel_idx or i in zero_n:
                    continue
                coef, *_ = np.linalg.lstsq(amat, v, rcond=None)
                resid = np.abs(amat @ coef - v).max()
                dependent[i] = (sel_idx, coef, resid)

    if len({s for s, _ in per_station_sets}) != 1:
        raise AssertionError(
            f"the independent set is not the same at every station: "
            f"{sorted({s for s, _ in per_station_sets})}")

    lam = {
        1: np.trace(np.einsum("nij,njk->nik", s, s), axis1=1, axis2=2),
        2: np.trace(np.einsum("nij,njk->nik", w, w), axis1=1, axis2=2),
        3: np.trace(np.einsum("nij,njk,nkl->nil", s, s, s), axis1=1, axis2=2),
        4: np.trace(np.einsum("nij,njk,nkl->nil", w, w, s), axis1=1, axis2=2),
        5: np.trace(np.einsum("nij,njk,nkl,nlm->nim", w, w, s, s), axis1=1, axis2=2),
    }
    if verbose:
        print(f"[audit] independent tensors: {independent}")
        print(f"[audit] identically zero:    {zero}")
        a2 = (0.5 * sig[0]) ** 2
        for i, (idx, coef, resid) in sorted(dependent.items()):
            terms = " ".join(f"{c:+.4f}*T{j}" for c, j in zip(coef, idx)
                             if abs(c) > 1e-10)
            scaled = " ".join(f"{c / a2:+.4f}*a^2*T{j}" for c, j in zip(coef, idx)
                              if abs(c) > 1e-10)
            print(f"[audit] T{i} = {terms}   (= {scaled})   resid={resid:.1e}")
        print(f"[audit] lambda_2 + lambda_1        max|.| = {np.abs(lam[2] + lam[1]).max():.2e}")
        print(f"[audit] lambda_3                   max|.| = {np.abs(lam[3]).max():.2e}")
        print(f"[audit] lambda_4                   max|.| = {np.abs(lam[4]).max():.2e}")
        print(f"[audit] lambda_5 + lambda_1^2/2    max|.| = "
              f"{np.abs(lam[5] + lam[1] ** 2 / 2).max():.2e}")
    return {"independent": independent, "zero": zero, "dependent": dependent}


def _self_test() -> None:
    from .dns import load_case, strain_rotation
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"[test] {label}: {'OK' if cond else 'FAIL'}  {detail}")

    # 1) THE AUDIT that the CHANNELS restriction rests on.
    rep = visibility_report(verbose=True)
    check("exactly three independent tensor directions",
          rep["independent"] == [1, 2, 3], f"independent = {rep['independent']}")
    check("T5 and T10 vanish identically", rep["zero"] == [5, 10], f"zero = {rep['zero']}")
    check("the other five are duplicates", sorted(rep["dependent"]) == [4, 6, 7, 8, 9],
          f"dependent = {sorted(rep['dependent'])}")

    # 1b) The audit says "dependent"; the docstring says exactly HOW. Assert the
    #     closed forms directly, so the derivation quoted in the module docstring
    #     is verified rather than merely consistent with a rank count.
    sg = np.linspace(0.3, 15.0, 32)
    a2 = (0.5 * sg) ** 2
    ss, ww = strain_rotation(sg)
    T = _basis_full(ss, ww)
    rel = {
        "T4 = -T3": T[3] + T[2],
        "T5 = 0": T[4],
        "T6 = -2a^2 T1": T[5] + 2 * a2[:, None, None] * T[0],
        "T7 = a^2 T2": T[6] - a2[:, None, None] * T[1],
        "T8 = a^2 T2": T[7] - a2[:, None, None] * T[1],
        "T9 = -2a^2 T3": T[8] + 2 * a2[:, None, None] * T[2],
        "T10 = 0": T[9],
    }
    scale = max(np.abs(t).max() for t in T)
    for label, resid in rel.items():
        check(f"  relation {label}", np.abs(resid).max() < 1e-10 * scale,
              f"max|resid| = {np.abs(resid).max():.1e}")

    # 2) The closed-form visible_basis must agree with the general construction.
    sig = np.linspace(0.3, 15.0, 32)
    s, w = strain_rotation(sig)
    full, vis = _basis_full(s, w), visible_basis(sig)
    err = max(np.abs(full[i] - vis[i]).max() for i in range(3))
    check("visible_basis matches _basis_full", err < 1e-12, f"max err = {err:.1e}")

    # 3) Every predicted b is trace-free by construction, for any g.
    b = anisotropy({"g1": "-0.09", "g2": "0.01*sig", "g3": "-0.02"}, sig, np.full_like(sig, 100.0))
    check("predicted b is trace-free", np.abs(np.trace(b, axis1=1, axis2=2)).max() < 1e-14,
          f"max|tr b| = {np.abs(np.trace(b, axis1=1, axis2=2)).max():.1e}")

    # 4) The linear eddy-viscosity model reproduces the Boussinesq relation
    #    b12 = -C_mu sigma/2, and leaves every normal component at zero -- the
    #    exact split between the anchor and the frontier.
    cmu = 0.09
    b = anisotropy({"g1": f"-{cmu}", "g2": "0", "g3": "0"}, sig, np.full_like(sig, 100.0))
    check("linear EVM gives b12 = -C_mu sigma/2",
          np.allclose(b[:, 0, 1], -cmu * sig / 2), "")
    check("linear EVM gives zero normal anisotropy",
          np.abs(np.diagonal(b, axis1=1, axis2=2)).max() < 1e-14, "")

    # 5) The a-priori map is SQUARE: solving the 3x3 system station-by-station
    #    reproduces the DNS anisotropy exactly. This is the degeneracy warning in
    #    executable form -- a-priori accuracy is reachable by construction, so it
    #    cannot be the thing that certifies a closure.
    c = load_case(1000)
    tens = visible_basis(c.sigma)
    comp = [(0, 1), (0, 0), (1, 1)]
    amat = np.stack([[t[:, i, j] for t in tens] for i, j in comp])       # (3,3,N)
    rhs = np.stack([c.b[:, i, j] for i, j in comp])                      # (3,N)
    gsol = np.linalg.solve(np.moveaxis(amat, 2, 0), np.moveaxis(rhs, 1, 0)[..., None])
    bfit = sum(gsol[:, n, 0][:, None, None] * tens[n] for n in range(3))
    check("basis spans the DNS anisotropy exactly (square map)",
          np.abs(bfit - c.b).max() < 1e-12, f"max err = {np.abs(bfit - c.b).max():.1e}")

    # 6) The clamp degrades instead of raising.
    bad, notes = clamp_spec({"g1": "-0.09", "g2": "yplus*3", "g3": "sqrt("})
    check("clamp drops illegal channels to 0", bad["g2"] == "0" and bad["g3"] == "0",
          f"notes = {notes}")
    over = ("0.01+0.02*sig-0.003*sig**2+0.0001*sig**3+0.002*ret-1e-6*ret**2"
            "+0.5*sig*ret+0.3*sig**2*ret")
    big, notes = clamp_spec({"g1": over, "g2": "0", "g3": "0"})
    check("clamp enforces the per-channel node cap", big["g1"] == "0", f"notes = {notes}")
    keep, notes = clamp_spec({"g1": "-0.09/(1.0+0.03*sig**2)*(1-exp(-ret/30))",
                              "g2": "0", "g3": "0"})
    check("clamp keeps a physically-motivated damping form", keep["g1"] != "0",
          f"g1 = {keep['g1']}")
    # The known passing closure must survive the clamp, or the benchmark has no
    # reachable solution. This is the solvability witness at the DSL level.
    witness = {"g1": "-0.069145*(ret/(ret+98.084))**2/(1+0.0032449*sig**2)",
               "g2": "-0.05044/(1+0.0553*sig**2)", "g3": "0.04035/(1+0.03238*sig**2)"}
    kept, notes = clamp_spec(witness)
    check("clamp preserves the known passing closure",
          all(kept[c] != "0" for c in CHANNELS) and spec_ops(kept) <= MAX_OPS_TOTAL,
          f"ops = {spec_ops(kept)}/{MAX_OPS_TOTAL}, notes = {notes}")
    # The TOTAL budget bites even when every channel is individually legal.
    wide = {c: "-0.09/(1.0+0.03*sig**2)*(1-exp(-ret/30))" for c in CHANNELS}
    tot, notes = clamp_spec(wide)
    check("clamp enforces the total node budget",
          spec_ops(tot) <= MAX_OPS_TOTAL and any(tot[c] == "0" for c in CHANNELS),
          f"ops = {spec_ops(tot)}, notes = {notes}")

    # 7) Fingerprints separate different closures and identify equal ones written
    #    differently.
    ret = np.full_like(sig, 100.0)
    f_a = fingerprint_of(anisotropy({"g1": "-0.09", "g2": "0", "g3": "0"}, sig, ret))
    f_b = fingerprint_of(anisotropy({"g1": "-0.18/2", "g2": "0", "g3": "0"}, sig, ret))
    f_c = fingerprint_of(anisotropy({"g1": "-0.07", "g2": "0", "g3": "0"}, sig, ret))
    check("fingerprint identifies equivalent specs", np.allclose(f_a, f_b), "")
    check("fingerprint separates distinct specs", not np.allclose(f_a, f_c), "")

    print("\n[test] closure.py:", "ALL OK" if ok else "FAILURES PRESENT")


if __name__ == "__main__":
    _self_test()
