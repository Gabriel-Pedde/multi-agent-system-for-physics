"""
The ANSATZ SOLVER: from "h has this structure with these unknowns" to the
integrable sub-variety of the ansatz, as explicit symbolic constraints.

This is what turns the evaluator from a yes/no oracle into a collaborator. A
hypothesis with `solve: true` is not a claim that its parameters are free; it is
an ansatz -- "U(1) charge conservation, this sparsity pattern, these unknowns"
-- and the solver returns where in that ansatz the chain is integrable:

  1. FIND POINTS. Minimise the integrability residual vector (the min-over-g
     Reshetikhin residual of integrability.py) from several random starts.
     Converged points with a genuine three-site Q3 are kept; trivial ones
     (commuting densities, which the residual also zeroes) are discarded.
  2. LOCAL DIMENSION. At each point, k = n - rank(dr/dx). The best point is the
     one on the highest-dimensional component: a family beats an isolated point.
  3. SAMPLE THE COMPONENT. Step along random tangent directions and project back
     onto the variety, so all samples lie on the SAME component.
  4. RELATIONS. Fit polynomial relations of degree 1, 2, then 3 through the
     samples (null space of the monomial matrix). Coefficients are rationalised
     when they are within 1e-7 of a small fraction.
  5. SOLVED FORM. sympy.solve the relations for n - k of the unknowns (linear
     monomials preferred as pivots), pick the branch through the found point,
     and VERIFY the resulting family at fresh random points of the remaining
     parameters. Only a verified family is returned as constraints.

What this is not: a symbolic Groebner computation. It returns the component the
search lands on, not every component, and it identifies relations only when
they are polynomial of degree <= 3 in the ansatz parameters. A transcendental
parametrisation (cosh eta) is found as points with a dimension, not as a
formula; the evaluation then reports those points and the residual.

The null to beat (from the problem statement): direct numerical minimisation
over the raw entries finds points on the variety but returns gauge-scrambled
numbers, not families. The solver differs in working inside a STRUCTURED
ansatz, so the relations it finds are relations between meaningful
parameters, and in returning only what it has verified symbolically.
"""

from __future__ import annotations

import itertools
import time
from fractions import Fraction

import numpy as np
import sympy
from scipy.optimize import least_squares

from .integrability import TOL_NONTRIVIAL, TOL_RESIDUAL, Chain, normalise, reshetikhin
from .operators import compile_operator, substitute_constraints

TOL_POINT = 1e-10            # residual norm that counts as "on the variety"
MAX_SOLVE_ATTEMPTS = 6       # choices of which parameters to solve for
SOLVE_TIMEOUT_S = 15.0       # per sympy.solve call (hard: run in a forked worker)
SOLVER_CHAIN_L = {2: 5, 3: 4, 4: 4}   # L = 4 suffices for [Q2,Q3] (CdL23 fn. 4); verified at full L


def _residual_vector(h: np.ndarray, d: int, ch: Chain) -> np.ndarray:
    """The min-over-g residual of reshetikhin(), as a real vector for LM."""
    hn = normalise(h)
    if hn is None or not np.all(np.isfinite(hn)):
        return None
    from .integrability import three_site
    X = ch.X
    q3 = three_site(hn, d)
    Q2X = ch.total(hn, X, 2)
    Q3X = ch.total(q3, X, 3)
    C0 = ch.total(hn, Q3X, 2) - ch.total(q3, Q2X, 3)
    GX = ch.two_site_sums(X)
    K = d ** 4
    Q2GX = ch.total(hn, GX.reshape(GX.shape[:-2] + (K * ch.m,)), 2).reshape(GX.shape)
    A = np.moveaxis(Q2GX - ch.two_site_sums(Q2X), -2, -1).reshape(-1, K)
    b = C0.reshape(-1)
    x, *_ = np.linalg.lstsq(A, -b, rcond=1e-12)
    r = (b + A @ x) / np.sqrt(ch.m)
    return np.concatenate([r.real, r.imag])


def _monomials(n: int, deg: int):
    out = []
    for dgr in range(deg + 1):
        out += list(itertools.combinations_with_replacement(range(n), dgr))
    return out


def _monomial_matrix(pts: np.ndarray, monos) -> np.ndarray:
    return np.array([[np.prod([p[i] for i in m]) if m else 1.0 for m in monos] for p in pts])


def _rationalise(c: float) -> sympy.Expr:
    f = Fraction(c).limit_denominator(64)
    if abs(float(f) - c) < 1e-7 * max(1.0, abs(c)):
        return sympy.Rational(f.numerator, f.denominator)
    return sympy.Float(round(c, 10))


def _relations(pts: np.ndarray, n: int, codim: int, syms) -> list[sympy.Expr] | None:
    """Polynomial relations of the lowest degree <= 3 that cut out `codim`
    independent conditions on the sample cloud."""
    scale = np.maximum(np.abs(pts).max(axis=0), 1e-12)
    for deg in (1, 2, 3):
        monos = _monomials(n, deg)
        if len(monos) + 4 > len(pts):
            return None
        A = _monomial_matrix(pts / scale, monos)
        A = A / np.maximum(np.linalg.norm(A, axis=0), 1e-300)
        _, s, vh = np.linalg.svd(A)               # vh is (M, M): N > M samples
        null = vh[int((s > 1e-8 * s[0]).sum()):]
        if null.shape[0] < codim:
            continue
        # reduced echelon form with linear monomials as preferred pivots, so the
        # relations come out solved for single parameters where possible
        order = sorted(range(len(monos)), key=lambda j: (len(monos[j]) != 1, len(monos[j]), j))
        M = null.copy()
        rows, piv = [], []
        for j in order:
            if len(rows) == M.shape[0]:
                break
            cand = [r for r in range(M.shape[0]) if r not in rows]
            r = max(cand, key=lambda r: abs(M[r, j]))
            if abs(M[r, j]) < 1e-6:
                continue
            M[r] = M[r] / M[r, j]
            for q in range(M.shape[0]):
                if q != r:
                    M[q] = M[q] - M[q, j] * M[r]
            rows.append(r)
            piv.append(j)
        rels = []
        colnorm = np.linalg.norm(_monomial_matrix(pts / scale, monos), axis=0)
        for r in rows:
            # undo the column normalisation and the per-parameter scaling
            coeffs = M[r] / np.maximum(colnorm, 1e-300)
            expr = 0
            for c, m in zip(coeffs, monos):
                if abs(c) < 1e-9 * np.abs(coeffs).max():
                    continue
                unscale = np.prod([scale[i] for i in m]) if m else 1.0
                expr += c / unscale * sympy.Mul(*[syms[i] for i in m])
            # normalise the largest coefficient to 1, then rationalise
            poly = sympy.Poly(sympy.expand(expr), *syms)
            big = max(abs(float(v)) for v in poly.coeffs())
            expr = sum(_rationalise(float(v) / big) * sympy.Mul(*[s ** e for s, e in zip(syms, mon)])
                       for mon, v in poly.terms())
            rels.append(sympy.expand(expr))
        return rels
    return None


def solve_ansatz(expr: sympy.Expr, params: list[str], d: int, budget_s: float = 60.0,
                 seed: int = 13) -> dict:
    """Find the integrable sub-variety of an ansatz. Returns a dict with
    `status` in {"family", "points", "none"} and, for "family", `constraints`
    (solved form, verified)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n = len(params)
    fn = compile_operator(expr, d, params)
    ch = Chain(d, SOLVER_CHAIN_L.get(d, 4))

    def r(x):
        v = _residual_vector(fn(x), d, ch)
        return np.full(2 * ch.m * d ** ch.L, 1e2) if v is None else v

    def project(x0, nfev):
        sol = least_squares(r, x0, method="trf", max_nfev=nfev, xtol=1e-15, ftol=1e-15,
                            gtol=1e-15)
        return sol.x, float(np.linalg.norm(sol.fun))

    def jac_rank(x):
        J = np.array([(r(x + e) - r(x - e)) / (2e-6) for e in 1e-6 * np.eye(n)]).T
        s = np.linalg.svd(J, compute_uv=False)
        # Absolute floor as well as relative: on an everywhere-integrable ansatz
        # J is pure finite-difference roundoff (~1e-10), and a relative test alone
        # counted that noise as full rank and called the 6-vertex ansatz
        # "isolated points". Genuine entries are O(1e-2..1) since h is normalised.
        return int((s > max(1e-5 * s[0], 1e-6)).sum()), J

    found = []
    best_res = np.inf
    for _ in range(8):
        if time.time() - t0 > budget_s * 0.5:
            break
        x0 = rng.uniform(0.3, 1.5, size=n) * rng.choice([-1, 1], size=n)
        try:
            x, res = project(x0, 40 * (n + 1))
        except Exception:                           # noqa: BLE001
            continue
        best_res = min(best_res, res)
        if res > TOL_POINT:
            continue
        rr = reshetikhin(fn(x), d)
        if rr["q3"] < TOL_NONTRIVIAL:
            continue
        rank, J = jac_rank(x)
        found.append((n - rank, res, x, J))
    if not found:
        return {"status": "none", "best_residual": best_res,
                "note": f"no non-trivial integrable point found in the ansatz "
                        f"(best residual {best_res:.2e} from 8 starts)"}
    found.sort(key=lambda f: (-f[0], f[1]))
    k, res, xstar, J = found[0]
    out = {"status": "points", "local_dim": int(k), "n_params": n,
           "point": {p: round(float(v), 8) for p, v in zip(params, xstar)},
           "n_points": len(found),
           "dims_found": sorted({int(f[0]) for f in found}, reverse=True)}
    if k == 0:
        out["note"] = "isolated integrable point(s) only"
        return out
    if k == n:
        out["note"] = "the whole ansatz is integrable (no constraint needed)"
        out["status"] = "family"
        out["constraints"] = {}
        return out
    # sample the component through xstar
    _, _, vh = np.linalg.svd(J)
    tangent = vh[n - k:].T                          # (n, k)
    pts = [xstar]
    need = len(_monomials(n, 3 if n <= 4 else 2)) + 8
    tries = 0
    while len(pts) < need and tries < 3 * need and time.time() - t0 < budget_s:
        tries += 1
        step = tangent @ rng.normal(size=k) * 0.25 * (1 + np.abs(xstar).mean())
        try:
            x, res = project(xstar + step, 15 * (n + 1))
        except Exception:                           # noqa: BLE001
            continue
        if res < TOL_POINT and np.linalg.norm(x - xstar) < 3 * (1 + np.abs(xstar).max()):
            pts.append(x)
    pts = np.array(pts)
    out["n_samples"] = len(pts)
    syms = [sympy.Symbol(p) for p in params]
    rels = _relations(pts, n, n - k, syms)
    if not rels:
        out["note"] = (f"a {k}-dimensional integrable component was found but no "
                       f"polynomial relations of degree <= 3 describe it")
        return out
    rels = _independent_subset(rels, syms, xstar, n - k)
    out["relations"] = [str(e) + " = 0" for e in rels]
    # solve for n - k parameters, preferring ones that appear linearly
    lin = [s for s in syms if all(sympy.degree(e, s) <= 1 for e in rels)]
    order = lin + [s for s in syms if s not in lin]
    for attempt, unknowns in enumerate(itertools.combinations(order, n - k)):
        left = budget_s - (time.time() - t0)
        if attempt >= MAX_SOLVE_ATTEMPTS or left < 2:
            break
        sols = _solve_with_timeout(rels, list(unknowns), min(SOLVE_TIMEOUT_S, left))
        for sol in sols:
            if set(sol) != set(unknowns):
                continue
            free = [s for s in syms if s not in unknowns]
            point = dict(zip(syms, xstar))
            try:
                vals = [complex(sol[u].subs({f: point[f] for f in free})) for u in unknowns]
            except Exception:                       # noqa: BLE001
                continue
            if not np.allclose(vals, [point[u] for u in unknowns], atol=1e-5):
                continue                            # a different branch
            cons = {str(u): sympy.sstr(sympy.simplify(sol[u]), full_prec=False) for u in unknowns}
            fam, err = substitute_constraints(expr, cons)
            if fam is None:
                continue
            ok = _verify_family(fam, [str(f) for f in free], d, rng)
            if ok:
                out.update(status="family", constraints=cons, free=[str(f) for f in free])
                return out
    out["note"] = "relations found but no solved form verified as an integrable family"
    return out


def _solve_worker(rels, unknowns, conn):
    try:
        sols = sympy.solve(rels, unknowns, dict=True)
        conn.send([{str(k): sympy.srepr(v) for k, v in sol.items()} for sol in sols])
    except Exception:                               # noqa: BLE001
        conn.send([])
    conn.close()


def _solve_with_timeout(rels, unknowns, seconds: float) -> list[dict]:
    """sympy.solve under a HARD timeout. A polynomial system of a few quadrics
    can make sympy run for many minutes (measured: one 6-parameter 19-vertex
    ansatz overran a 90 s budget by >10 min inside solve), and sympy cannot be
    interrupted in-process, so the call runs in a forked worker that is killed
    on timeout."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_solve_worker, args=(rels, unknowns, send), daemon=True)
    proc.start()
    send.close()
    out = []
    if recv.poll(seconds):
        try:
            raw = recv.recv()
            out = [{sympy.Symbol(k): sympy.sympify(v) for k, v in sol.items()} for sol in raw]
        except (EOFError, Exception):               # noqa: BLE001
            out = []
    if proc.is_alive():
        proc.kill()
    proc.join(1)
    return out


def _independent_subset(rels, syms, xstar, codim: int) -> list:
    """The null space of the monomial matrix holds every relation of the ideal
    up to the fitted degree -- typically many more than the codimension, most of
    them combinations with float coefficients. Keep a minimal set that cuts out
    the component locally: clean relations first (all-rational coefficients,
    fewest terms), each admitted only if its gradient at the found point raises
    the rank."""
    def clean(e):
        coeffs = sympy.Poly(e, *syms).coeffs()
        return (any(isinstance(c, sympy.Float) for c in coeffs), len(coeffs))
    point = dict(zip(syms, xstar))
    chosen, grads = [], []
    for e in sorted(rels, key=clean):
        g = [complex(sympy.diff(e, s).subs(point)) for s in syms]
        trial = np.array(grads + [g])
        if np.linalg.matrix_rank(trial, tol=1e-6 * max(1.0, np.abs(trial).max())) > len(grads):
            chosen.append(e)
            grads.append(g)
        if len(chosen) == codim:
            break
    return chosen


def _verify_family(expr: sympy.Expr, free: list[str], d: int, rng, points: int = 3) -> bool:
    fn = compile_operator(expr, d, free)
    for _ in range(points):
        x = rng.uniform(0.3, 1.5, size=len(free)) * rng.choice([-1, 1], size=len(free))
        h = fn(x)
        if not np.all(np.isfinite(h)):
            return False
        rr = reshetikhin(h, d)
        if not (rr["res"] < TOL_RESIDUAL and rr["q3"] > TOL_NONTRIVIAL):
            return False
    return True


if __name__ == "__main__":
    # The 8-vertex ansatz with free a1 a4 b c d: integrable components include
    # XYZ (a1 = a4) and the free-fermion line; the solver must find one and
    # return it as a verified constraint.
    from .operators import parse_operator
    e, _ = parse_operator("a*E(0,0,0,0) + b*E(0,1,1,0) + b*E(1,0,0,1) + c*E(0,1,0,1) + c*E(1,0,1,0)"
                          " + w*E(0,0,1,1) + w*E(1,1,0,0) + z*E(1,1,1,1)")
    from .operators import parameters
    t = time.time()
    out = solve_ansatz(e, parameters(e), 2)
    print(f"{time.time() - t:.1f}s", out)
