"""
The hypothesis space: TWO-SITE HAMILTONIAN DENSITIES h on C^d (x) C^d, written
as operator expressions with free symbolic parameters.

A hypothesis is a FAMILY: an expression h(params; d) that the proposer claims
gives an integrable nearest-neighbour chain H = sum_n h_{n,n+1} for every value
of its free parameters (optionally restricted by solved-form constraints), at a
fixed local dimension d in {2, 3} or for general d ("any").

THE DSL. An expression is a polynomial in NONCOMMUTING two-site operators with
commuting scalar coefficients:

    product  A*B   is the matrix product A @ B (B acts first)
    power    A**n  is the n-th matrix power (n a non-negative integer)
    sum      A + B, scalar multiples c*A; a bare scalar c means c*Id

Operator atoms (all built for the current d, basis |0>, ..., |d-1>):
    Id            identity on both sites
    P             permutation |ab> -> |ba>
    K             sum_{a,b} |aa><bb|  (Temperley-Lieb / trace operator, K*K = d*K)
    Pg            graded permutation, state d-1 fermionic: sl(d-1|1)
    Deq, Dlt, Dgt sum_a E_aa(x)E_aa, sum_{a<b} E_aa(x)E_bb, sum_{a>b} E_aa(x)E_bb
    Xlt, Xgt      sum_{a<b} E_ab(x)E_ba, sum_{a>b} E_ab(x)E_ba   (P = Xlt + Xgt + Deq)
    Sx1 Sy1 Sz1 Sp1 Sm1, Sx2 ... Sm2   spin-(d-1)/2 operators on site 1 / site 2
    SS            Sx1*Sx2 + Sy1*Sy2 + Sz1*Sz2
    Z1 Z2 X1 X2   Z_d clock diag(w^a) and shift |a> -> |a+1 mod d>,  w = exp(2 pi i/d)
    J1 J2         all-ones d x d matrix on site 1 / site 2 (= sum_k X^k)
    E(i,j,k,l)    two-site matrix unit |ij><kl|        (fixed d only, 0-based)
    e1(a,b) e2(a,b)  E_ab on site 1 / site 2           (fixed d only)
Scalars: numbers, the symbol d, the imaginary unit I, pi, and the functions
exp log sqrt sin cos tan sinh cosh tanh. Every other name is a free parameter.

COMPILATION. An expression is expanded once into sum_t c_t(params) * M_t, where
M_t is a fixed product of atom matrices for the given d, and c_t is a lambdified
scalar. Evaluating h at a parameter point is then a weighted sum of fixed
matrices -- cheap enough to sit inside the inner loop of the gauge matcher and
the variety solver.

Run the self-test:  python -m modular_MAS.spinchain.operators
"""

from __future__ import annotations

import functools
import re

import numpy as np
import sympy
from sympy.parsing.sympy_parser import (auto_number, auto_symbol, factorial_notation,
                                        implicit_multiplication, parse_expr,
                                        repeated_decimals)

# ── the alphabet ─────────────────────────────────────────────────────────────

ATOMS: tuple[str, ...] = (
    "Id", "P", "K", "Pg", "Deq", "Dlt", "Dgt", "Xlt", "Xgt",
    "Sx1", "Sy1", "Sz1", "Sp1", "Sm1", "Sx2", "Sy2", "Sz2", "Sp2", "Sm2", "SS",
    "Z1", "Z2", "X1", "X2", "J1", "J2",
)
UNIT_FUNCS: tuple[str, ...] = ("E", "e1", "e2")          # fixed-d matrix units
SCALAR_FUNCS = {"exp": sympy.exp, "log": sympy.log, "sqrt": sympy.sqrt,
                "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan,
                "sinh": sympy.sinh, "cosh": sympy.cosh, "tanh": sympy.tanh}
D_SYMBOL = sympy.Symbol("d", positive=True)

ATOM_MEANING = {
    "Id": "identity", "P": "permutation |ab>->|ba> (SU(d) Heisenberg / Sutherland)",
    "K": "sum_ab |aa><bb| (Temperley-Lieb, O(d)-invariant; K*K = d*K)",
    "Pg": "graded permutation with state d-1 fermionic (sl(d-1|1), t-J at d=3)",
    "Deq": "sum_a E_aa(x)E_aa", "Dlt": "sum_{a<b} E_aa(x)E_bb", "Dgt": "sum_{a>b} E_aa(x)E_bb",
    "Xlt": "sum_{a<b} E_ab(x)E_ba", "Xgt": "sum_{a>b} E_ab(x)E_ba",
    "SS": "S1.S2 for spin s=(d-1)/2", "Z1": "clock diag(w^a) on site 1",
    "X1": "shift |a>->|a+1 mod d> on site 1", "J1": "all-ones matrix on site 1",
}

MAX_NODES = 160          # sympy tree nodes of the unexpanded expression
MAX_PARAMS = 6           # free parameters after constraints are substituted
MAX_TERMS = 400          # expanded noncommutative terms (guards (A+B)**12)
MAX_POWER = 6            # largest operator power

_NAME_OK = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,11}$")


class _UnitFn(sympy.Function):
    """Matrix-unit atoms E(i,j,k,l), e1(a,b), e2(a,b): noncommutative operators
    with integer arguments."""
    is_commutative = False


class E(_UnitFn):
    nargs = 4


class e1(_UnitFn):
    nargs = 2


class e2(_UnitFn):
    nargs = 2


_UNIT_CLASSES = {"E": E, "e1": e1, "e2": e2}
_ATOM_SYMBOLS = {a: sympy.Symbol(a, commutative=False) for a in ATOMS}

_GLOBAL = {"Integer": sympy.Integer, "Float": sympy.Float, "Rational": sympy.Rational,
           "Symbol": sympy.Symbol, "Function": sympy.Function, "I": sympy.I,
           "pi": sympy.pi, **SCALAR_FUNCS}
_LOCAL = {**_ATOM_SYMBOLS, **_UNIT_CLASSES, "d": D_SYMBOL}
_TRANSFORMS = (auto_symbol, repeated_decimals, auto_number, factorial_notation)
# Off by default. When set (the recall probe does), an expression that fails to
# parse is retried with juxtaposition read as the product: "a E(0,1,1,0)" and
# "b (Sz1 + Sz2)" are notation slips, not wrong answers. The stored h is the
# canonical text, so nothing downstream ever sees the lenient form.
LENIENT = False


# ── parsing ──────────────────────────────────────────────────────────────────

def _node_count(expr) -> int:
    return sum(1 for _ in sympy.preorder_traversal(expr))


def parse_operator(text: str, max_nodes: int = MAX_NODES) -> tuple[sympy.Expr | None, str]:
    """Parse an operator expression. Returns (expr, error). `max_nodes` caps the
    size of HYPOTHESES; catalogue entries lift it."""
    src = str(text or "").strip()
    if not src:
        return None, "empty expression"
    if "@" in src:
        src = src.replace("@", "*")      # numpy habit; * is already the matrix product
    try:
        expr = parse_expr(src, local_dict=dict(_LOCAL), global_dict=dict(_GLOBAL),
                          transformations=_TRANSFORMS, evaluate=True)
    except Exception as exc:                          # noqa: BLE001
        if not LENIENT:
            return None, f"parse error: {type(exc).__name__}: {exc}"
        try:
            expr = parse_expr(src, local_dict=dict(_LOCAL), global_dict=dict(_GLOBAL),
                              transformations=_TRANSFORMS + (implicit_multiplication,),
                              evaluate=True)
        except Exception:                             # noqa: BLE001
            return None, f"parse error: {type(exc).__name__}: {exc}"
    if not isinstance(expr, sympy.Expr):
        return None, f"not an expression: {type(expr).__name__}"
    for fn in expr.atoms(sympy.Function):
        name = type(fn).__name__
        if name in UNIT_FUNCS:
            if not all(a.is_Integer and int(a) >= 0 for a in fn.args):
                return None, f"{name}{fn.args}: arguments must be non-negative integers"
        elif name not in SCALAR_FUNCS:
            return None, f"function {name} not allowed; scalar functions are {sorted(SCALAR_FUNCS)}"
    for pw in expr.atoms(sympy.Pow):
        if not pw.base.is_commutative:
            if not (pw.exp.is_Integer and 0 <= int(pw.exp) <= MAX_POWER):
                return None, (f"operator power {pw} must have an integer exponent "
                              f"0..{MAX_POWER}")
    for fn in expr.atoms(sympy.Function):
        if type(fn).__name__ in SCALAR_FUNCS and not all(a.is_commutative for a in fn.args):
            return None, f"{fn}: scalar functions take scalar arguments only (no operators)"
    bad = [s.name for s in expr.free_symbols
           if s.is_commutative and s != D_SYMBOL and not _NAME_OK.match(s.name)]
    if bad:
        return None, f"bad parameter name(s) {bad}"
    n = _node_count(expr)
    if n > max_nodes:
        return None, f"too complex: {n} nodes > {max_nodes}"
    return expr, ""


def parse_scalar(text: str) -> tuple[sympy.Expr | None, str]:
    expr, err = parse_operator(text)
    if expr is None:
        return None, err
    if not expr.is_commutative:
        return None, f"constraint {text!r} contains operators; it must be a scalar expression"
    return expr, ""


def parameters(expr: sympy.Expr) -> list[str]:
    """Free scalar parameters of an expression (excluding d), sorted."""
    return sorted(s.name for s in expr.free_symbols if s.is_commutative and s != D_SYMBOL)


def uses_units(expr: sympy.Expr) -> bool:
    return any(type(f).__name__ in UNIT_FUNCS for f in expr.atoms(sympy.Function))


def atoms_used(expr: sympy.Expr) -> list[str]:
    names = {s.name for s in expr.free_symbols if not s.is_commutative}
    names |= {type(f).__name__ for f in expr.atoms(sympy.Function)
              if type(f).__name__ in UNIT_FUNCS}
    return sorted(names)


def substitute_constraints(expr: sympy.Expr, constraints: dict) -> tuple[sympy.Expr | None, str]:
    """Apply solved-form constraints {param: scalar expression}. Up to 4 passes so
    chained constraints resolve; a cycle is an error."""
    subs = {}
    for name, rhs in (constraints or {}).items():
        name = str(name).strip()
        if not _NAME_OK.match(name):
            return None, f"constraint target {name!r} is not a parameter name"
        val, err = parse_scalar(rhs)
        if val is None:
            return None, f"constraint {name}: {err}"
        subs[sympy.Symbol(name)] = val
    out = expr
    for _ in range(4):
        new = out.subs(subs)
        if new == out:
            break
        out = new
    left = {s.name for s in out.free_symbols} & {k.name for k in subs}
    if left:
        return None, f"constraints are cyclic in {sorted(left)}"
    return out, ""


# ── atom matrices ────────────────────────────────────────────────────────────

def _spin(d: int):
    s = (d - 1) / 2.0
    m = s - np.arange(d)                          # Sz eigenvalues s, s-1, ..., -s
    sz = np.diag(m).astype(complex)
    sp = np.zeros((d, d), complex)
    for k in range(1, d):                         # S+ |m> = sqrt(s(s+1)-m(m+1)) |m+1>
        sp[k - 1, k] = np.sqrt(s * (s + 1) - m[k] * (m[k] + 1))
    sm = sp.conj().T
    sx, sy = (sp + sm) / 2, (sp - sm) / 2j
    return sx, sy, sz, sp, sm


@functools.lru_cache(maxsize=16)
def atom_matrices(d: int) -> dict[str, np.ndarray]:
    """Every operator atom as a d^2 x d^2 complex matrix (index a*d+b for |ab>)."""
    one = np.eye(d, dtype=complex)
    eu = lambda a, b: np.outer(one[a], one[b])                     # noqa: E731
    kr = np.kron
    m: dict[str, np.ndarray] = {}
    m["Id"] = np.eye(d * d, dtype=complex)
    P = np.zeros((d * d, d * d), complex)
    K = np.zeros_like(P)
    Pg = np.zeros_like(P)
    for a in range(d):
        for b in range(d):
            P[b * d + a, a * d + b] = 1
            K[a * d + a, b * d + b] = 1
            sign = -1.0 if (a == d - 1 and b == d - 1) else 1.0
            Pg[b * d + a, a * d + b] = sign
    m["P"], m["K"], m["Pg"] = P, K, Pg
    m["Deq"] = sum(kr(eu(a, a), eu(a, a)) for a in range(d))
    m["Dlt"] = sum((kr(eu(a, a), eu(b, b)) for a in range(d) for b in range(d) if a < b),
                   np.zeros_like(P))
    m["Dgt"] = sum((kr(eu(a, a), eu(b, b)) for a in range(d) for b in range(d) if a > b),
                   np.zeros_like(P))
    m["Xlt"] = sum((kr(eu(a, b), eu(b, a)) for a in range(d) for b in range(d) if a < b),
                   np.zeros_like(P))
    m["Xgt"] = sum((kr(eu(a, b), eu(b, a)) for a in range(d) for b in range(d) if a > b),
                   np.zeros_like(P))
    sx, sy, sz, sp, sm = _spin(d)
    for name, op in (("Sx", sx), ("Sy", sy), ("Sz", sz), ("Sp", sp), ("Sm", sm)):
        m[name + "1"], m[name + "2"] = kr(op, one), kr(one, op)
    m["SS"] = kr(sx, sx) + kr(sy, sy) + kr(sz, sz)
    w = np.exp(2j * np.pi / d)
    Z = np.diag(w ** np.arange(d))
    X = np.roll(np.eye(d, dtype=complex), 1, axis=0)                # |a> -> |a+1>
    J = np.ones((d, d), complex)
    for name, op in (("Z", Z), ("X", X), ("J", J)):
        m[name + "1"], m[name + "2"] = kr(op, one), kr(one, op)
    return m


def _unit_matrix(name: str, args: tuple[int, ...], d: int) -> np.ndarray:
    if any(a >= d for a in args):
        raise ValueError(f"{name}{args}: index out of range for d={d}")
    one = np.eye(d, dtype=complex)
    if name == "E":
        i, j, k, l = args
        out = np.zeros((d * d, d * d), complex)
        out[i * d + j, k * d + l] = 1
        return out
    a, b = args
    eab = np.outer(one[a], one[b])
    return np.kron(eab, one) if name == "e1" else np.kron(one, eab)


def _factor_matrix(f, d: int) -> np.ndarray:
    if isinstance(f, sympy.Symbol):
        return atom_matrices(d)[f.name]
    if isinstance(f, sympy.Pow):
        return np.linalg.matrix_power(_factor_matrix(f.base, d), int(f.exp))
    if isinstance(f, _UnitFn):
        return _unit_matrix(type(f).__name__, tuple(int(a) for a in f.args), d)
    raise ValueError(f"cannot interpret operator factor {f}")


# ── compilation ──────────────────────────────────────────────────────────────

class CompiledH:
    """h(params) = sum_t c_t(params) M_t at a fixed d."""

    def __init__(self, terms, params: list[str], d: int):
        self.terms = terms            # list of (callable, matrix)
        self.params = params
        self.d = d

    def __call__(self, values) -> np.ndarray:
        vals = [complex(v) for v in np.atleast_1d(values)] if self.params else []
        out = np.zeros((self.d ** 2, self.d ** 2), complex)
        with np.errstate(all="ignore"):
            for fn, M in self.terms:
                c = complex(fn(*vals))
                if c != 0:
                    out = out + c * M
        return out


def compile_operator(expr: sympy.Expr, d: int, params: list[str] | None = None) -> CompiledH:
    """Expand expr into sum_t c_t M_t at dimension d. Raises ValueError on an
    expression that is not a polynomial in the atoms (e.g. exp(P))."""
    params = parameters(expr) if params is None else params
    e = sympy.expand(expr.subs(D_SYMBOL, d))
    terms_raw = sympy.Add.make_args(e)
    if len(terms_raw) > MAX_TERMS:
        raise ValueError(f"expands to {len(terms_raw)} operator terms > {MAX_TERMS}")
    syms = [sympy.Symbol(p) for p in params]
    grouped: dict[tuple, sympy.Expr] = {}
    keyed_mats: dict[tuple, np.ndarray] = {}
    for t in terms_raw:
        c_part, nc_part = t.args_cnc()
        coef = sympy.Mul(*c_part)
        key = tuple(sympy.srepr(f) for f in nc_part)
        if key not in keyed_mats:
            M = np.eye(d * d, dtype=complex)
            for f in nc_part:
                M = M @ _factor_matrix(f, d)
            keyed_mats[key] = M
        grouped[key] = grouped.get(key, 0) + coef
    terms = []
    for key, coef in grouped.items():
        if any(not s.is_commutative for s in coef.free_symbols):
            raise ValueError("operator inside a scalar function")
        fn = sympy.lambdify(syms, coef, modules=[{"sqrt": np.emath.sqrt,
                                                  "log": np.emath.log}, "numpy"])
        terms.append((fn, keyed_mats[key]))
    return CompiledH(terms, params, d)


def node_count(expr: sympy.Expr) -> int:
    return _node_count(expr)


def canonical_text(expr: sympy.Expr) -> str:
    return sympy.sstr(expr, full_prec=False)


# ── self-test ────────────────────────────────────────────────────────────────

def _self_test() -> None:
    for d in (2, 3, 4):
        m = atom_matrices(d)
        assert np.allclose(m["P"], m["Xlt"] + m["Xgt"] + m["Deq"])
        assert np.allclose(m["K"] @ m["K"], d * m["K"])
        s = (d - 1) / 2
        # S1.S2 has eigenvalues (j(j+1) - 2s(s+1))/2, j = 0..2s; P = sum_j (-1)^(2s-j) Pi_j
        ev = np.linalg.eigvals(m["SS"]).real
        assert abs(ev.max() - s * s) < 1e-9
        assert np.allclose(m["J1"], sum(np.linalg.matrix_power(m["X1"], k) for k in range(d)))
    # Spin-1/2: P = (1 + 4 S.S)/2 ; spin-1: P = S.S + (S.S)^2 - 1
    e, _ = parse_operator("P - (Id + 4*SS)/2")
    assert np.allclose(compile_operator(e, 2)([]), 0)
    e, _ = parse_operator("P - (SS + SS**2 - 1)")
    assert np.allclose(compile_operator(e, 3)([]), 0)
    e, err = parse_operator("a*P + b*K + cosh(eta)*Deq + E(0,1,1,0)")
    assert e is not None, err
    assert parameters(e) == ["a", "b", "eta"]
    c = compile_operator(e, 3)
    h = c([0.5, 0.25, 0.1])
    assert h.shape == (9, 9) and np.isfinite(h).all()
    assert parse_operator("exp(P)")[0] is None
    assert parse_operator("P**k")[0] is None
    sub, err = substitute_constraints(e, {"b": "a**2", "eta": "2*b"})
    assert sub is not None and parameters(sub) == ["a"], (err, sub)
    print("operators self-test OK")


if __name__ == "__main__":
    _self_test()
