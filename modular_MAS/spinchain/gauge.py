"""
Gauge-equivalence of a candidate density to a catalogued family -- the
automatic novelty grader.

Two densities define the same integrable model when one maps to the other
under (DLPR19 sec. 3; CdL23 sec. 3.1)
    local basis change     h -> (V(x)V) h (V(x)V)^-1,  V in GL(d)
    normalisation          h -> c h + s Id
    telescoping terms      h -> h + A(x)1 - 1(x)A
    discrete maps          h -> P h P,  h^T,  P h^T P
Twists and symmetry fields are NOT searched here: the catalogue families carry
them in their own parametrisation where they exist (CdL23 report that twists
relate none of the 4x4 models; their 6vA carries its twist explicitly; the d = 3
Perk-Schultz entries carry twist phases and Cartan fields). That keeps the
search space to V and the family parameters, and keeps the spectral prefilter
below exact. (`integrability.moduli` DOES quotient twists and fields: counting
genuine parameters and deciding equivalence are different questions.)

TWO STAGES.
 1. Spectral prefilter (necessary condition, cheap). The periodic Hamiltonians
    H_L = sum_n h_{n,n+1} at L = 3, 4 are invariant under all four maps above
    up to conjugation by V^(x)L and an affine rescaling, and conjugation commutes
    with the translation T. So the scale-free moments of tr(H_L^k T^b) must agree.
    A family whose parameters cannot reproduce them is skipped in milliseconds,
    and when they can, the fitted parameters seed stage 2.
 2. Direct fit (the decision). Spectral data are blind to Jordan structure:
    DLPR19 note that classes 5 and 6 have exactly the spectrum of 1 - 2P (XXX)
    while not being diagonalisable, so a spectral match alone would call two
    genuinely distinct classes "known XXX". The decision is therefore made by
    solving for the gauge map itself,

        min_{V, p} || h_c - Pi_{span(W K(p) W^-1, Id, telescoping)} h_c ||
                   / || h_c - Pi_{span(Id, telescoping)} h_c ||,   W = V(x)V,

    with the linear parts eliminated exactly. A match requires the residual
    below TOL_MATCH AND cond(V) below MAX_COND: a fit that drives V singular is
    approaching the CLOSURE of the orbit, which is precisely how DLPR19 found
    new classes (their eq. 6.1-6.3: the map to XXZ degenerates at c = 0).

A failed search is "no map found", not a proof of inequivalence. The self-test
recovers every catalogue entry from a randomly gauge-transformed copy.

Run the self-test:  python -m modular_MAS.spinchain.gauge [d ...]
"""

from __future__ import annotations

import functools
import time

import numpy as np
from scipy.optimize import least_squares

from .catalogue import Family, families, generic_moduli
from .integrability import Chain, _tel, full_torus, normalise, symmetry_algebra

TOL_MATCH = 1e-10    # true matches converge to ~1e-15; 5e-8 was a fit creeping to a closure point
TOL_SPECTRAL = 1e-5
MAX_COND = 1e4
STARTS = 4
SPECTRAL_STARTS = 6
SPECTRAL_L = (3, 4)


def _perm(d: int) -> np.ndarray:
    P = np.zeros((d * d, d * d))
    for a in range(d):
        for b in range(d):
            P[b * d + a, a * d + b] = 1
    return P


def variants(h: np.ndarray, d: int) -> list[tuple[str, np.ndarray]]:
    P = _perm(d)
    return [("id", h), ("PhP", P @ h @ P), ("T", h.T.copy()), ("PTP", P @ h.T @ P)]


@functools.lru_cache(maxsize=8)
def _fixed_basis(d: int) -> np.ndarray:
    """Orthonormal basis of span(Id, telescoping terms)."""
    cols = [np.eye(d * d).reshape(-1)]
    for k in range(d * d):
        A = np.zeros((d, d))
        A.flat[k] = 1
        cols.append(_tel(A, d).reshape(-1))
    u, s, _ = np.linalg.svd(np.array(cols).T, full_matrices=False)
    return u[:, s > 1e-10 * s[0]]


def _perp(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return v - Q @ (Q.conj().T @ v)


# ── stage 1: spectral invariants ─────────────────────────────────────────────

@functools.lru_cache(maxsize=8)
def _chain_maps(d: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each L: (E, T) with E the linear map vec(h) -> vec(H_L) and T the
    translation, so H_L of any h is one matrix-vector product."""
    out = []
    for L in SPECTRAL_L:
        D = d ** L
        ch = Chain(d, L, m=1)
        eye = np.eye(D).reshape((d,) * L + (D,))
        cols = []
        for k in range(d ** 4):
            u = np.zeros(d ** 4, complex)
            u[k] = 1
            U = u.reshape(d * d, d * d)
            H = np.zeros((D, D), complex)
            for n in range(L):
                H += ch.apply(U, eye, n, 2).reshape(D, D)
            cols.append(H.reshape(-1))
        E = np.array(cols).T
        T = np.moveaxis(eye, list(range(L)), [(i + 1) % L for i in range(L)]).reshape(D, D)
        out.append((E, T))
    return out


def spectral_features(h: np.ndarray, d: int) -> np.ndarray | None:
    """Scale-, shift-, gauge- and discrete-map-invariant moments of the periodic
    Hamiltonians, momentum-resolved. None for (numerically) nilpotent spectra,
    where every moment vanishes and the prefilter carries no information."""
    feats = []
    hv = h.reshape(-1)
    for E, T in _chain_maps(d):
        D = T.shape[0]
        H = (E @ hv).reshape(D, D)
        Hc = H - np.trace(H) / D * np.eye(D)
        mom = {}
        P = np.eye(D, dtype=complex)
        # Transposition and P h P (spatial reflection) send T -> T^-1, so only
        # the reflection-symmetric combination T^b + T^-b is an invariant. With
        # T^b alone a transposed gauge copy of a family missed its own spectral
        # fit (graded Perk-Schultz, DPP model 6).
        Ti = T.T
        Tb = [np.eye(D), T + Ti, T @ T + Ti @ Ti]
        for k in range(1, 7):
            P = P @ Hc
            for b in range(3):
                mom[k, b] = np.sum(P * Tb[b].T) / D          # tr(P T^b)/D
        m2 = mom[2, 0]
        if abs(m2) < 1e-10 * max(1.0, np.linalg.norm(Hc) ** 2 / D):
            return None
        feats += [mom[4, 0] / m2 ** 2, mom[6, 0] / m2 ** 3, mom[3, 0] ** 2 / m2 ** 3,
                  mom[3, 0] * mom[5, 0] / m2 ** 4]
        for b in (1, 2):
            feats += [mom[2, b] / m2, mom[4, b] / m2 ** 2, mom[1, b] ** 2 / m2,
                      mom[1, b] * mom[3, b] / m2 ** 2]
    f = np.array(feats)
    return np.concatenate([f.real, f.imag])


def _spectral_fit(fam: Family, target: np.ndarray, rng, deadline: float) -> list[np.ndarray]:
    """Parameter points of `fam` reproducing the target spectral features. []
    when none is found (the family cannot match)."""
    d, n = fam.d, fam.n
    scale = max(1.0, np.linalg.norm(target))

    def feats(p):
        hn = normalise(fam.fn(p))
        if hn is None:
            return None
        return spectral_features(hn, d)

    if n == 0:
        f = feats(np.zeros(0))
        return [np.zeros(0, complex)] if f is not None and np.linalg.norm(f - target) < TOL_SPECTRAL * scale else []

    def resid(x):
        f = feats(x[:n] + 1j * x[n:])
        if f is None or not np.all(np.isfinite(f)):
            return np.full(target.size, 1e3)
        return (f - target) / scale

    hits = []
    for _ in range(SPECTRAL_STARTS + 2 * n):   # more parameters, more basins
        if time.time() > deadline:
            break
        p0 = fam.draw(rng)
        x0 = np.concatenate([p0.real, p0.imag + 0.05 * rng.normal(size=n)])
        try:
            sol = least_squares(resid, x0, method="lm", max_nfev=60 * (2 * n + 1),
                                xtol=1e-14, ftol=1e-14)
        except Exception:                           # noqa: BLE001
            continue
        if np.linalg.norm(sol.fun) < TOL_SPECTRAL:
            hits.append(sol.x[:n] + 1j * sol.x[n:])
            if len(hits) >= 2:
                break
    return hits


# ── stage 2: direct gauge fit ────────────────────────────────────────────────

class _Fit:
    def __init__(self, hc: np.ndarray, fam: Family, d: int):
        self.d, self.fam, self.n = d, fam, fam.n
        self.Q = _fixed_basis(d)
        self.t = _perp(hc.reshape(-1), self.Q)
        self.scale = max(np.linalg.norm(self.t), 1e-300)

    def unpack(self, x):
        d, n = self.d, self.n
        k = 2 * d * d
        V = (x[:d * d] + 1j * x[d * d:k]).reshape(d, d)
        return V, x[k:k + n] + 1j * x[k + n:k + 2 * n]

    def residual(self, x):
        V, p = self.unpack(x)
        try:
            Vi = np.linalg.inv(V)
        except np.linalg.LinAlgError:
            return np.full(2 * self.d ** 4, 1e3)
        K = self.fam.fn(p)
        if not np.all(np.isfinite(K)):
            return np.full(2 * self.d ** 4, 1e3)
        k = _perp((np.kron(V, V) @ K @ np.kron(Vi, Vi)).reshape(-1), self.Q)
        kk = np.vdot(k, k).real
        r = self.t if kk < 1e-300 else self.t - (np.vdot(k, self.t) / kk) * k
        r = r / self.scale
        return np.concatenate([r.real, r.imag])

    def run(self, V0, p0) -> tuple[float, float]:
        x0 = np.concatenate([V0.real.ravel(), V0.imag.ravel(), p0.real, p0.imag])
        x, res = self._lm(x0, 60)
        if TOL_MATCH <= res < 1e-5:
            # Polish a promising fit before judging it: a true match stalled at
            # 1e-10 by the iteration cap (7-vertex A did, at 8.6e-11) must not
            # hinge on which side of TOL_MATCH it stopped.
            x, res = self._lm(x, 400)
        V, _ = self.unpack(x)
        return res, float(np.linalg.cond(V))

    def _lm(self, x0, per_var: int):
        try:
            sol = least_squares(self.residual, x0, method="lm",
                                max_nfev=per_var * (x0.size + 1), xtol=1e-15, ftol=1e-15)
        except Exception:                           # noqa: BLE001
            return x0, np.inf
        return sol.x, float(np.linalg.norm(sol.fun))


def match(h: np.ndarray, d: int, fams: list[Family] | None = None, starts: int = STARTS,
          seed: int = 5, budget_s: float = 60.0, min_moduli: int = 0) -> dict:
    """Find a catalogued family gauge-equivalent to h. Families are tried in
    order of increasing generic moduli, then parameter count, so the first hit is
    the most specific. `min_moduli`: h is a generic point of a family with that
    many moduli, and only a family with at least as many can contain it.

    Returns {"cid", "variant", "res", "cond", "spectral_hits", "tried", "timeout"};
    cid is None when no map was found."""
    rng = np.random.default_rng(seed)
    hn = normalise(h)
    if hn is None:
        return {"cid": None, "error": "h is a multiple of the identity", "tried": []}
    if fams is None:
        fams = [f for f in families(d) if generic_moduli(f.cid) >= min_moduli]
        fams = sorted(fams, key=lambda f: (generic_moduli(f.cid), f.n))
    target = spectral_features(hn, d)
    t0 = time.time()
    deadline = t0 + budget_s
    sym_c = symmetry_algebra(hn, d)
    dim_c, torus_c = sym_c.shape[1], full_torus(sym_c, d)
    tried, spec_hits, best = [], [], (np.inf, None)
    timeout = {"cid": None, "tried": tried, "spectral_hits": spec_hits, "timeout": True}
    for fam in fams:
        if time.time() > deadline:
            return {**timeout, "best_res": best[0], "best_cid": best[1]}
        # Symmetry prefilter: special members of a family have at least the
        # symmetry of a generic one, so a candidate with less cannot match.
        dim_f, torus_f = family_signature(fam, rng)
        if dim_c < dim_f or (torus_f and not torus_c):
            continue
        if target is not None:
            seeds = _spectral_fit(fam, target, rng, deadline)
            if not seeds:
                continue
            spec_hits.append(fam.cid)
        else:                       # nilpotent spectrum: no prefilter, random p
            seeds = [fam.draw(rng) for _ in range(2)]
        tried.append(fam.cid)
        fits = [(vname, _Fit(hv, fam, d)) for vname, hv in variants(hn, d)]
        for s in range(starts):
            V0 = np.eye(d) + (0.0 if s == 0 else 0.6) * (rng.normal(size=(d, d))
                                                         + 1j * rng.normal(size=(d, d)))
            p0 = seeds[s % len(seeds)] if fam.n else np.zeros(0)
            for vname, fit in fits:
                if time.time() > deadline:
                    return {**timeout, "best_res": best[0], "best_cid": best[1]}
                res, cond = fit.run(V0, p0)
                if res < best[0]:
                    best = (res, fam.cid)
                if res < TOL_MATCH and cond < MAX_COND:
                    return {"cid": fam.cid, "variant": vname, "res": res, "cond": cond,
                            "spectral_hits": spec_hits, "tried": tried, "timeout": False}
    return {"cid": None, "best_res": best[0], "best_cid": best[1], "tried": tried,
            "spectral_hits": spec_hits, "timeout": False}


_GENERIC_SIG: dict[str, tuple[int, bool]] = {}


def family_signature(fam: Family, rng) -> tuple[int, bool]:
    """(dim of the symmetry algebra, full torus?) of a GENERIC family member,
    taken as the minimum over two random members."""
    if fam.cid not in _GENERIC_SIG:
        sigs = []
        for _ in range(2):
            s = symmetry_algebra(fam.fn(fam.draw(rng)), fam.d)
            sigs.append((s.shape[1], full_torus(s, fam.d)))
        _GENERIC_SIG[fam.cid] = (min(x[0] for x in sigs), all(x[1] for x in sigs))
    return _GENERIC_SIG[fam.cid]


# ── self-test: recover every entry from a random gauge copy of itself ────────

def random_gauge(h: np.ndarray, d: int, rng) -> np.ndarray:
    V = np.eye(d) + 0.5 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    W = np.kron(V, V)
    A = rng.normal(size=(d, d))
    out = (1.7 - 0.4j) * W @ h @ np.linalg.inv(W) + 0.3 * np.eye(d * d) + 0.5 * _tel(A, d)
    return variants(out, d)[int(rng.integers(4))][1]


def _self_test(d_list=(2, 3)) -> None:
    rng = np.random.default_rng(42)
    fails = []
    for d in d_list:
        for fam in families(d):
            h = random_gauge(fam.fn(fam.draw(rng)), d, rng)
            t = time.time()
            m = match(h, d)
            ok = m.get("cid") is not None
            print(f"{'ok ' if ok else 'MISS'} {fam.cid} -> {m.get('cid')} "
                  f"({m.get('variant')}, res={m.get('res', m.get('best_res')):.1e}, "
                  f"spectral {len(m['spectral_hits'])}/{len(families(d))}, "
                  f"{time.time() - t:.1f}s)  {fam.name}", flush=True)
            if not ok:
                fails.append(fam.cid)
    from .operators import atom_matrices
    m2 = atom_matrices(2)
    bad = (m2["Sx1"] @ m2["Sx2"] + 0.6 * m2["Sy1"] @ m2["Sy2"] + 1.3 * m2["Sz1"] @ m2["Sz2"]
           + 0.5 * (m2["Sz1"] + m2["Sz2"]))
    m = match(bad, 2)
    print(f"non-integrable control -> {m.get('cid')} (best res {m.get('best_res')})")
    assert m.get("cid") is None
    print(f"gauge self-test: {len(fails)} misses {fails}")


if __name__ == "__main__":
    import sys
    _self_test(tuple(int(a) for a in sys.argv[1:]) or (2, 3))
