"""
The catalogue of KNOWN integrable two-site densities: the reference against
which novelty is graded and the answer key of the d = 2 benchmark.

NEVER SHOWN TO THE AGENTS. Prompts see only an opaque class id (e.g. "C2-07")
when a hypothesis matches an entry, so a benchmark campaign cannot read the
list of classes it is supposed to rediscover. Names and references appear only
in the console, the report and coverage.py.

Each entry is a FAMILY of constant Hamiltonian densities, in the gauge-fixed
representative its paper prints. Pointwise families: a non-difference-form
model H(u) contributes the set of matrices H(u0), its free functions and their
derivatives at u0 becoming independent constants (the integrability test is a
statement about one constant density, see integrability.py).

d = 2 is COMPLETE (every regular 4x4 solution of the YBE):
  * de Leeuw, Pribytok & Ryan, arXiv:1904.12005 (DLPR19): difference form,
    14 classes -- 8 of <= 8-vertex type (6.5-6.9) and 6 new ones (6.10-6.22).
  * Corcoran & de Leeuw, arXiv:2306.10423 (CdL23): non-difference form,
    completing the classification -- 4 new models (4.5, 4.8, 4.11, 4.15), and
    the 6-/8-vertex free-fermion models 6vB, 8vB and the off-diagonal model.
  The diagonal 4-vertex class is omitted: it is trivial (commuting densities)
  and the non-triviality gate rejects it before matching.

d = 3 is PARTIAL. What is here:
  * SU(3)/U_q(sl3) and graded sl(2|1) Perk-Schultz (difference form);
  * the six non-difference 15-vertex models of de Leeuw, Paletta & Pribytok,
    arXiv:2010.11231 (DPP20, Tables 1-2), which with [19,37] there complete the
    15-vertex (U(1)^2-symmetric) class;
  * SO(3)-invariant points: Babujian-Takhtajan (= O(3)), Temperley-Lieb (K),
    Uimin-Lai-Sutherland (= P);
  * Fateev-Zamolodchikov spin-1 (U_q(sl2)), derived by exact symbolic fusion;
  * the four 19-vertex models of Kluemper, Matveenko & Zittartz,
    cond-mat/9409116 (KMZ94), built numerically from their Boltzmann weights.
  Known d = 3 families NOT yet here (so a match against them is not detected,
  and a hypothesis landing on one is reported "unmatched"): Izergin-Korepin
  A2^(2), the remaining Idzumi-Tokihiro-Arai 19-vertex
  solutions, osp(1|2), the PT-invariant 19-vertex models (1010.1274), and twisted
  or graded variants beyond the ones listed. The 15-vertex class is handled
  structurally instead (problem-side `classified_sector`): a d = 3 hypothesis
  with a full U(1)^2 torus is in a completely classified sector and never
  counts as new, matched or not.

Every entry is verified by `python -m modular_MAS.spinchain.catalogue`: it must
pass the integrability test and be non-trivial at random parameter values. An
entry that fails is a transcription error and the self-test says which.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np

from .operators import compile_operator, parse_operator, parameters, substitute_constraints

@dataclass
class Family:
    cid: str                     # opaque id shown to agents
    name: str                    # human name (console/report only)
    d: int
    ref: str
    expr: str = ""               # DSL expression (when not built numerically)
    constraints: dict = field(default_factory=dict)
    build: object = None         # callable params -> matrix, for numeric entries
    nparams: int = 0
    sample: object = None        # callable rng -> parameter vector in the valid range

    @functools.cached_property
    def fn(self):
        if self.build is not None:
            return self.build
        e, err = parse_operator(self.expr, max_nodes=10 ** 6)
        if e is None:
            raise ValueError(f"{self.cid}: {err}")
        if self.constraints:
            e, err = substitute_constraints(e, self.constraints)
            if e is None:
                raise ValueError(f"{self.cid}: {err}")
        c = compile_operator(e, self.d)
        self.nparams = len(c.params)
        return c

    @property
    def n(self) -> int:
        self.fn                    # compiling a DSL entry sets nparams
        return self.nparams

    def draw(self, rng) -> np.ndarray:
        if self.sample is not None:
            return np.asarray(self.sample(rng), complex)
        k = self.n
        return rng.uniform(0.4, 1.6, size=k) * rng.choice([-1, 1], size=k) + 0j


def _matrix(rows: list[list[str]]) -> str:
    """A matrix printed in a paper -> DSL sum of matrix units E(i,j,k,l),
    basis |00>, |01>, ..., row-major (the papers' convention)."""
    n = len(rows)
    d = int(round(np.sqrt(n)))
    terms = []
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            v = str(val).strip()
            if v in ("0", ""):
                continue
            terms.append(f"({v})*E({r // d},{r % d},{c // d},{c % d})")
    return " + ".join(terms) or "0"


# ── d = 2 (complete) ─────────────────────────────────────────────────────────

D2 = [
    Family("C2-01", "XXZ (6-vertex, a1 = a4)", 2, "DLPR19 eq. 6.6 H2",
           _matrix([["a1", 0, 0, 0], [0, "b1", "c1", 0], [0, "c2", "b2", 0], [0, 0, 0, "a1"]])),
    Family("C2-02", "XXZ in a field (6-vertex)", 2, "DLPR19 eq. 6.6 H3",
           _matrix([["a1", 0, 0, 0], [0, "b1", "c1", 0], [0, "c2", "b2", 0],
                    [0, 0, 0, "-a1-b1-b2"]])),
    Family("C2-03", "7-vertex A", 2, "DLPR19 eq. 6.7 H4",
           _matrix([["a1", 0, 0, "d1"], [0, "a1+b1", "c1", 0], [0, "-c1", "a1-b1", 0],
                    [0, 0, 0, "a1"]])),
    Family("C2-04", "7-vertex B", 2, "DLPR19 eq. 6.7 H5",
           _matrix([["a1", 0, 0, "d1"], [0, "a1-c2", "c1", 0], [0, "c2", "a1-c1", 0],
                    [0, 0, 0, "a1-c1-c2"]])),
    Family("C2-05", "XYZ (8-vertex)", 2, "DLPR19 eq. 6.8 H6",
           _matrix([["a1", 0, 0, "d1"], [0, "b1", "c1", 0], [0, "c1", "b1", 0], ["d2", 0, 0, "a1"]])),
    Family("C2-06", "8-vertex B", 2, "DLPR19 eq. 6.8 H7",
           _matrix([["a1", 0, 0, "d1"], [0, "b1", "c1", 0], [0, "c1", "b1", 0],
                    ["d2", 0, 0, "2*b1-a1"]])),
    Family("C2-07", "8-vertex C", 2, "DLPR19 eq. 6.9 H8",
           _matrix([["a1", 0, 0, "d1"], [0, "a1", "b1", 0], [0, "-b1", "a1", 0], ["d2", 0, 0, "a1"]])),
    Family("C2-08", "DLPR class 1 (nilpotent)", 2, "DLPR19 eq. 6.10",
           _matrix([[0, "a1", "a2", 0], [0, "a5", 0, "a3"], [0, 0, "-a5", "a4"], [0, 0, 0, 0]]),
           constraints={"a3": "a2*a4/a1"}),
    Family("C2-09", "DLPR class 2 (nilpotent)", 2, "DLPR19 eq. 6.12",
           _matrix([[0, "a2", "a3-a2", "a5"], [0, "a1", 0, "a4"], [0, 0, "-a1", "a3-a4"],
                    [0, 0, 0, 0]])),
    Family("C2-10", "DLPR class 3 (= CdL model 5)", 2, "DLPR19 eq. 6.14; CdL23 eq. 4.18",
           _matrix([["-a1", "(2*a1-a2)*a3", "(2*a1+a2)*a3", 0], [0, "a1-a2", 0, 0],
                    [0, 0, "a1+a2", 0], [0, 0, 0, "-a1"]])),
    Family("C2-11", "DLPR class 4", 2, "DLPR19 eq. 6.18",
           _matrix([["a1", "a2", "a2", "a3"], [0, "-a1", 0, "a4"], [0, 0, "-a1", "a4"],
                    [0, 0, 0, "a1"]])),
    Family("C2-12", "DLPR class 5", 2, "DLPR19 eq. 6.20",
           _matrix([["a1", "a2", "-a2", 0], [0, "-a1", "2*a1", "a3"], [0, "2*a1", "-a1", "-a3"],
                    [0, 0, 0, "a1"]])),
    Family("C2-13", "DLPR class 6 (11-vertex, = CdL model 6)", 2, "DLPR19 eq. 6.22; CdL23 eq. 4.21",
           _matrix([["a1", "a2", "a2", 0], [0, "-a1", "2*a1", "-a2"], [0, "2*a1", "-a1", "-a2"],
                    [0, 0, 0, "a1"]])),
    Family("C2-14", "CdL model 1 (nilpotent A)", 2, "CdL23 eq. 4.5",
           _matrix([[0, "g", "f", 0], [0, 0, 0, "A*f"], [0, 0, 0, "A*g"], [0, 0, 0, 0]])),
    Family("C2-15", "CdL model 2 (nilpotent B)", 2, "CdL23 eq. 4.8",
           _matrix([[0, "g", "f", "k"], [0, 0, 0, "g"], [0, 0, 0, "f"], [0, 0, 0, 0]])),
    Family("C2-16", "CdL model 3", 2, "CdL23 eq. 4.11",
           _matrix([[0, "g+f*G", "-g+f*G", "2*f"], [0, "f", 0, 0], [0, 0, "f", 0], [0, 0, 0, 0]])),
    Family("C2-17", "CdL model 4 (XXX deformation)", 2, "CdL23 eq. 4.15",
           _matrix([[0, "g+2*f*G", "g-2*f*G", "4*f*(A-G**2)"], [0, "-f", "f", "g+2*f*G"],
                    [0, "f", "-f", "g-2*f*G"], [0, 0, 0, 0]])),
    Family("C2-18", "6vB free fermion", 2, "CdL23 eq. 4.30",
           _matrix([[0, 0, 0, 0], [0, "-G", "k", 0], [0, 1, "-G", 0], [0, 0, 0, "-2*G"]])),
    Family("C2-19", "8vB free fermion", 2, "CdL23 eq. 4.33",
           _matrix([[0, 0, 0, "A*f"], [0, "f*cos(G)/sin(G)", "(f-g/2)/sin(G)", 0],
                    [0, "(f+g/2)/sin(G)", "f*cos(G)/sin(G)", 0], ["A*f", 0, 0, "2*f*cos(G)/sin(G)"]])),
    Family("C2-20", "off-diagonal 8-vertex", 2, "CdL23 eq. 4.36",
           _matrix([[0, 0, 0, "g"], [0, 0, "f", 0], [0, "-f", 0, 0], ["g", 0, 0, 0]])),
]


# ── d = 3 (partial) ──────────────────────────────────────────────────────────

def _dpp_class1(h55, h66, h99):
    rows = [[0] * 9 for _ in range(9)]
    rows[1][3], rows[6][2], rows[7][5] = "b", "a", "c"        # h24, h73, h86 (1-based)
    rows[4][4], rows[5][5], rows[8][8] = h55, h66, h99
    return _matrix(rows)


def _dpp_class2(model: int):
    rows = [[0] * 9 for _ in range(9)]
    if model == 5:     # h42, h55, h99; pointwise x = g1 - g2, y = 2 g1 + g2, z = e^{2(G1-G2)}
        rows[3][1], rows[4][4], rows[8][8] = "-2*x*z/3", "2*x", "2*y"
    else:              # h42, h73, h55, h99; x = g +- I', y = g -+ I', z = e^{2(G +- I)}
        rows[3][1], rows[6][2], rows[4][4], rows[8][8] = "-2*x*z/3", "-2*a*x*z/3", "2*x", "2*y"
    return _matrix(rows)


def _fz_rows() -> list[list[str]]:
    rows = [["0"] * 9 for _ in range(9)]
    diag_a = "2*(5*q**4 + 2*q**2 + 5)"
    diag_b = "q**4 + 4*q**2 + 1"
    for i, v in ((0, diag_a), (8, diag_a), (1, diag_b), (3, diag_b), (5, diag_b), (7, diag_b),
                 (2, "-2*(4*q**4 + 7*q**2 + 4)"), (6, "-2*(4*q**4 + 7*q**2 + 4)"),
                 (4, "4*(-2*q**4 + q**2 - 2)")):
        rows[i][i] = v
    for i, j in ((1, 3), (3, 1), (5, 7), (7, 5)):
        rows[i][j] = "18*q**2"
    rows[2][6] = rows[6][2] = "-18*q**2"
    rows[2][4] = rows[6][4] = "9*(q**2 + 1)**2"
    rows[4][2] = rows[4][6] = "36*q**2"
    return rows


# KMZ94: three-state vertex models with ice rule and the symmetries of eq. (4);
# weights (5) a b c e g p d, models I-IV of eqs. (6), (7), (10), (12). Spin values
# 1, 0, -1 -> basis 0, 1, 2. R^{mu alpha}_{nu beta} = <nu beta| R |mu alpha>, and
# the chain density is H = R(0)^{-1} R'(0) (regular: R(0) = P).

_KMZ_REPS = {"a": (1, 1, 1, 1), "b": (-1, 1, -1, 1), "c": (-1, 1, 1, -1),
             "e": (1, 0, 0, 1), "g": (1, -1, 0, 0), "p": (0, 1, 0, 1), "d": (0, 0, 0, 0)}


@functools.lru_cache(maxsize=1)
def _kmz_orbits() -> dict:
    """Which of the 7 weights each of the 19 allowed vertices carries, by closing
    the representatives under the symmetries R^{mu a}_{nu b} = R^{-mu -a}_{-nu -b}
    = R^{a mu}_{b nu} = R^{nu b}_{mu a}."""
    maps = (lambda m, a, n, b: (-m, -a, -n, -b), lambda m, a, n, b: (a, m, b, n),
            lambda m, a, n, b: (n, b, m, a))
    out = {}
    for w, rep in _KMZ_REPS.items():
        orbit, todo = {rep}, [rep]
        while todo:
            v = todo.pop()
            for f in maps:
                u = f(*v)
                if u not in orbit:
                    orbit.add(u)
                    todo.append(u)
        for v in orbit:
            assert v not in out or out[v] == w, (v, w, out.get(v))
            out[v] = w
    assert len(out) == 19
    return out


def _kmz_R(weights: dict) -> np.ndarray:
    idx = {1: 0, 0: 1, -1: 2}
    R = np.zeros((9, 9), complex)
    for (mu, al, nu, be), w in _kmz_orbits().items():
        R[idx[nu] * 3 + idx[be], idx[mu] * 3 + idx[al]] = weights[w]
    return R


def _kmz_weights(model: str, u, lam: complex = 0.0) -> dict:
    U = np.exp(u)
    if model == "I":
        a = (4 - U ** 4) / (3 * U ** 2)
        b = 2 * (U ** 4 - 1) / (3 * U ** 2)
        c = (U ** 4 + 2) / (3 * U ** 2)
        # The PDF layout of eq. (6) reads "e = a/U, g = U sqrt2 b"; of the
        # readings of g, only U b / sqrt(2) is integrable (the others give
        # res ~ 0.1), and it matches model II's g = sqrt(alpha) b / U pattern.
        return {"a": a, "b": b, "c": c, "e": a / U, "g": U * b / np.sqrt(2), "p": 0, "d": 1}
    if model == "II":
        al = (np.sqrt(5) + 1) / 2
        a = al * (al ** 2 - U ** 4) / (U ** 2 * (U ** 4 + al))
        b = al * U ** 2 * (U ** 4 - 1) / (U ** 4 + al)
        c = al ** 2 * U ** 2 / (U ** 4 + al)
        return {"a": a, "b": b, "c": c, "e": U * a, "g": np.sqrt(al) / U * b, "p": 0, "d": 1}
    if model == "III":            # Delta > 1 branch (10a); a = c = d, b = g = 0
        a = np.sinh(lam + u) / np.sinh(lam)
        p = np.sinh(u) / np.sinh(lam)
        return {"a": a, "b": 0, "c": a, "e": 1, "g": 0, "p": p, "d": a}
    if model == "IV":             # free-fermion branch (12a, upper signs)
        a = np.cosh(u) + np.cosh(lam) * np.sinh(u)
        dd = np.cosh(u) - np.cosh(lam) * np.sinh(u)
        p = np.sinh(lam) * np.sinh(u)
        return {"a": a, "b": 0, "c": a, "e": 1, "g": 0, "p": p, "d": dd}
    raise ValueError(model)


def _kmz_density(model: str, lam: complex = 0.0) -> np.ndarray:
    """H = R(0)^{-1} R'(0) by complex-step differentiation (the weights are real
    analytic in u, so Im R(i t)/t is the exact derivative to machine precision)."""
    t = 1e-20
    R0 = _kmz_R(_kmz_weights(model, 0.0, lam)).real
    dR = _kmz_R(_kmz_weights(model, 1j * t, lam)).imag / t
    return np.linalg.solve(R0, dR).astype(complex)


def _kmz_family(model: str, with_lambda: bool):
    if not with_lambda:
        return lambda p: _kmz_density(model)
    return lambda p: _kmz_density(model, complex(np.real(p[0])))


# Multiparametric Perk-Schultz: three independent twist phases t1 t2 t3 on the
# exchange terms and two Cartan fields f1 f2. The gauge matcher does not search
# twists or fields (gauge.py), so they must live in the family; all six are
# verified integrable at random values (res ~ 1e-16).
_PS_EXCHANGE = ("exp(t1)*E(0,1,1,0) + exp(-t1)*E(1,0,0,1) + exp(t2)*E(0,2,2,0) "
                "+ exp(-t2)*E(2,0,0,2) + exp(t3)*E(1,2,2,1) + exp(-t3)*E(2,1,1,2)")
_CARTAN_FIELDS = "f1*(e1(0,0)+e2(0,0)) + f2*(e1(1,1)+e2(1,1))"

D3 = [
    # The isolated SU(3) point is also the eta = t = f = 0 member of C3-01, but a
    # 6-parameter spectral fit reaching it from random starts timed out
    # (measured: h = P went "unmatched" after 46 s), so it gets its own exact entry.
    Family("C3-00", "Uimin-Lai-Sutherland SU(3) exchange", 3, "Uimin 1970; Lai 1974; Sutherland 1975",
           "P"),
    Family("C3-01", "U_q(sl3) Perk-Schultz, multiparametric, in Cartan fields", 3,
           "Perk & Schultz 1981; Jimbo 1986",
           f"{_PS_EXCHANGE} + cosh(eta)*Deq + sinh(eta)*(Dlt - Dgt) + {_CARTAN_FIELDS}"),
    Family("C3-02", "U_q(sl(2|1)) graded Perk-Schultz (q-deformed supersymmetric t-J)", 3,
           "Perk & Schultz 1981; Bracken et al.",
           f"{_PS_EXCHANGE} + cosh(eta)*(Deq - 2*E(2,2,2,2)) + sinh(eta)*(Dlt - Dgt) "
           f"+ {_CARTAN_FIELDS}"),
    Family("C3-03", "Babujian-Takhtajan (= O(3))", 3, "Babujian 1982; Takhtajan 1982", "SS - SS**2"),
    Family("C3-04", "Temperley-Lieb SO(3) (pure biquadratic)", 3, "Barber & Batchelor 1989; Kluemper 1989",
           "K"),
    # Fateev-Zamolodchikov spin-1 = U_q(sl2) spin-1 XXZ. Derived here by exact
    # symbolic fusion of two 6-vertex R-matrices (R_14(u-eta) R_13(u) R_24(u)
    # R_23(u+eta) on triplet (x) triplet, q = e^eta), H = P dN/du at u = 0 with
    # N = R / (tr(P R)/9); the common factor 1/(9(q^4-1)) is dropped. The same
    # code applied to the rational R = u + eta P returns Babujian-Takhtajan (the
    # matcher identifies it as C3-03), which is the check on the procedure.
    Family("C3-05", "Fateev-Zamolodchikov spin-1 (U_q(sl2), fused)", 3,
           "Zamolodchikov & Fateev 1980; Kulish, Reshetikhin & Sklyanin 1981",
           _matrix(_fz_rows())),
    # The self-dual S3 Potts chain is NOT here, and cannot be: it is integrable
    # on the Temperley-Lieb half-site lattice (one-site and two-site generators
    # alternate), so its boosted Q3 has range 2 in spin language and the
    # non-triviality gate reads it as trivial (q3 = 5e-16, measured). Models of
    # that kind are outside the regular-R-matrix framework this test targets.
] + [
    Family(f"C3-1{k}", f"DPP20 15-vertex class 1 model {k}", 3, "DPP20 Table 1",
           _dpp_class1(*v)) for k, v in enumerate(((1, 1, 1), (1, 1, 0), (0, 1, 1), (0, 1, 0)), 1)
] + [
    Family("C3-15", "DPP20 15-vertex class 2 model 5", 3, "DPP20 Table 2", _dpp_class2(5)),
    Family("C3-16", "DPP20 15-vertex class 2 model 6", 3, "DPP20 Table 2", _dpp_class2(6)),
    Family("C3-21", "KMZ94 19-vertex model I", 3, "KMZ94 eq. 6", build=_kmz_family("I", False)),
    Family("C3-22", "KMZ94 19-vertex model II", 3, "KMZ94 eq. 7", build=_kmz_family("II", False)),
    Family("C3-23", "KMZ94 19-vertex model III", 3, "KMZ94 eq. 10a", build=_kmz_family("III", True),
           nparams=1, sample=lambda rng: [rng.uniform(0.3, 1.5)]),
    Family("C3-24", "KMZ94 19-vertex model IV (free fermion)", 3, "KMZ94 eq. 12a",
           build=_kmz_family("IV", True), nparams=1, sample=lambda rng: [rng.uniform(0.3, 1.5)]),
]

CATALOGUE: dict[int, list[Family]] = {2: D2, 3: D3}
BY_ID = {f.cid: f for fams in CATALOGUE.values() for f in fams}


def families(d: int) -> list[Family]:
    return CATALOGUE.get(d, [])


_GENERIC_MODULI: dict[str, int] = {}


def generic_moduli(cid: str) -> int:
    """Gauge-invariant parameter count of a GENERIC member of a catalogued
    family. A hypothesis covers a class only if it has at least this many moduli;
    with fewer it has found a special point (XXX is a point of DLPR class 6)."""
    if cid not in _GENERIC_MODULI:
        from .integrability import moduli
        fam = BY_ID[cid]
        rng = np.random.default_rng(3)
        _GENERIC_MODULI[cid] = (max(moduli(fam.fn, fam.draw(rng), fam.d) for _ in range(2))
                                if fam.n else 0)
    return _GENERIC_MODULI[cid]


# ── self-test: every entry must be integrable and non-trivial ────────────────

def verify(d: int | None = None, points: int = 2, seed: int = 11) -> list[tuple[str, str, float, float]]:
    from .integrability import TOL_NONTRIVIAL, TOL_RESIDUAL, reshetikhin
    rng = np.random.default_rng(seed)
    out = []
    for dd, fams in CATALOGUE.items():
        if d is not None and dd != d:
            continue
        for f in fams:
            worst_res, worst_q3 = 0.0, np.inf
            for _ in range(points):
                r = reshetikhin(f.fn(f.draw(rng)), dd)
                worst_res, worst_q3 = max(worst_res, r["res"]), min(worst_q3, r["q3"])
            status = "ok" if worst_res < TOL_RESIDUAL and worst_q3 > TOL_NONTRIVIAL else "FAIL"
            out.append((f.cid, f.name, worst_res, worst_q3, status))
    return out


if __name__ == "__main__":
    rows = verify()
    for cid, name, res, q3, status in rows:
        print(f"{status:4s} {cid}  res={res:.1e}  q3={q3:.2e}  {name}")
    bad = [r for r in rows if r[-1] != "ok"]
    print(f"{len(rows) - len(bad)}/{len(rows)} catalogue entries verified")
    raise SystemExit(1 if bad else 0)
