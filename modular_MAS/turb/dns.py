"""
The ground truth: Lee & Moser (2015) turbulent-channel DNS, and the local
turbulence quantities an algebraic closure is graded against.

DATA. modular_MAS/turb/data/ vendors the published profile files of

    M. Lee & R. D. Moser, "Direct numerical simulation of turbulent channel
    flow up to Re_tau = 5200", J. Fluid Mech. 774, 395-415 (2015),
    <https://turbulence.oden.utexas.edu/channel2015/>

for Re_tau in {180, 550, 1000, 2000, 5200}, three files per case:

    *_mean_prof.dat      y/delta, y+, U+, dU+/dy+, W+, P+
    *_vel_fluc_prof.dat  y/delta, y+, u'u'+, v'v'+, w'w'+, u'v'+, u'w'+, v'w'+, k+
    *_RSTE_k_prof.dat    y/delta, y+, and the k-budget terms, of which we use
                         Viscous_Dissipation -> eps+

All three share the same wall-normal collocation grid (asserted on load).
Everything is in WALL UNITS (u_tau, nu), so nu+ = 1 and no dimensional
bookkeeping survives into the evaluator. The dissipation column is stored as a
POSITIVE magnitude and enters the budget with a minus sign (verified: the
balance closes to ~1e-5), so eps+ is that column as written.

WHAT A CLOSURE SEES. At each wall-normal station the mean velocity gradient is
A_ij = dU_i/dx_j with the single entry A_12 = dU+/dy+, so

    S_12 = S_21 = (1/2) dU/dy ,   W_12 = -W_21 = (1/2) dU/dy ,

and with the turbulence timescale T = k/eps the dimensionless Pope arguments are
S* = T S and W* = T W. The whole parallel-shear family is therefore controlled by
ONE scalar, the shear parameter

    sigma = T dU/dy = (k/eps) dU/dy ,

plus the turbulence Reynolds number Re_t = k^2/(nu eps) = k+^2/eps+, which is the
only other LOCAL, FRAME-INDIFFERENT quantity available. Wall distance is
deliberately NOT offered: y+ is a geometric input, and a closure that may use it
is a curve fit of this flow rather than a constitutive relation. Re_t is the
invariant that low-Reynolds-number damping functions actually depend on, so the
near-wall sector is reachable without smuggling in the geometry.

The target is the anisotropy tensor

    b_ij = <u_i u_j> / (2k) - delta_ij / 3 ,

which is trace-free by construction and, for this flow, has the structure

    b = [[b11, b12, 0], [b12, b22, 0], [0, 0, b33]] ,  b11 + b22 + b33 = 0.

So a channel exposes exactly THREE independent components: the shear b12 and two
normal differences. See closure.visibility_report() for the corresponding
statement about which Pope basis tensors are distinguishable here: a direction
the observables cannot see must not be offered as a move.

WHAT THE DATA SAYS ABOUT THE ANCHOR (measured, not quoted). In the log layer
the flow is in local equilibrium (P/eps = 0.93 ... 1.01 across the cases), where
the linear eddy-viscosity model reduces to b12 = -C_mu sigma / 2. The effective
C_mu the DNS implies is

    Re_tau    550     1000    2000    5200
    C_mu      0.073   0.061   0.052   0.045
    -uv/k     0.260   0.241   0.227   0.211

It is NOT the textbook 0.09, and it is NOT a constant: -uv+ saturates near 1
because the total stress does, while k+ keeps growing with Re_tau, so the ratio
drifts ~40% end to end. Two consequences that the gate design in channel.py
rests on: (i) the anchor tolerance must be loose enough that a
constant-coefficient linear model clears it, or the "rediscovery" target is
unreachable by the thing being rediscovered; (ii) Re_t has to be in the closure
alphabet, because without it no local algebraic closure can track that drift.
The self-test pins both facts.

THE MOMENTUM IDENTITY. Fully-developed channel flow obeys exactly

    dU+/dy+ + (-u'v'+) = 1 - y/delta ,

i.e. the total stress is linear. This is what makes the a-posteriori
propagation solve in channel.py cheap and stable, and it is verified against the
DNS in the self-test below to ~1e-3.

TRAIN / HELD-OUT. Gates are computed on TRAIN_CASES = (550, 1000, 2000).
Re_tau = 5200 is HELD OUT: never scored, never shown beside a target, used only
by a post-hoc generalisation check, so "passes the gates" and "extrapolates in
Reynolds number" stay separate claims. Re_tau = 180 is loaded but excluded from
both -- it has no log layer, and grading a high-Re asymptote on it would be a
tolerance argument rather than physics.

Run the self-test:  python -m modular_MAS.turb.dns
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

ALL_CASES: tuple[int, ...] = (180, 550, 1000, 2000, 5200)
TRAIN_CASES: tuple[int, ...] = (550, 1000, 2000)
HELD_OUT_CASES: tuple[int, ...] = (5200,)

# Wall-normal sampling. Stations are log-spaced in y+ from the edge of the
# viscous sublayer to the outer flow; the centreline is excluded because
# dU/dy -> 0 there, which makes both sigma and any eddy viscosity 0/0.
Y_MIN = 1.0
Y_MAX_FRAC = 0.85          # outermost station, as a fraction of Re_tau
N_STATIONS = 48

# Sector edges in y+ (the anchor/frontier split; see channel.py for the gates).
NEAR_WALL_MAX = 30.0
LOG_MIN = 30.0
LOG_MAX_FRAC = 0.30        # log layer taken as 30 < y+ < 0.3 Re_tau

# Where the NORMAL-stress components stop being representable at all, and hence
# where their gates begin. Both T2 and T3 scale as sigma^2, so any closure on
# this basis predicts b_normal ~ sigma^2. In the viscous sublayer the DNS does
# the opposite: at y+ = 1 the turbulence is already at the two-component wall
# limit (b22 = -1/3, b11 = +0.41) while sigma is only ~0.5, so reproducing it
# would need g2, g3 ~ 1/sigma^2 -- which diverges, and contradicts the isotropy
# requirement b -> 0 as sigma -> 0 head on. The blow-up is confined to y+ < 3
# (the exact station-by-station g2 runs -0.029 at y+=3.2 to -2.6 at y+=1); the
# cut at 5 leaves a margin. This is a real limitation of LOCAL algebraic
# closures -- the wall-blocking that produces the two-component limit is a
# nonlocal pressure effect, which is why near-wall Reynolds-stress models reach
# for elliptic relaxation instead -- so the sublayer is excluded from the normal
# gates rather than graded as a failure no hypothesis could avoid.
NORMAL_MIN_YP = 5.0


@dataclass(frozen=True)
class ChannelCase:
    """One DNS case, resampled onto the evaluation stations.

    Arrays are all shape (N_STATIONS,) except `b` (N, 3, 3). Wall units
    throughout: nu = 1, u_tau = 1.
    """
    re_tau: float
    nu: float
    u_tau: float
    yp: np.ndarray          # y+
    y_delta: np.ndarray     # y/delta
    up: np.ndarray          # U+
    dudy: np.ndarray        # dU+/dy+
    k: np.ndarray           # k+
    eps: np.ndarray         # eps+ (positive)
    uu: np.ndarray
    vv: np.ndarray
    ww: np.ndarray
    uv: np.ndarray
    b: np.ndarray           # anisotropy tensor, (N, 3, 3)
    sigma: np.ndarray       # shear parameter (k/eps) dU/dy
    re_t: np.ndarray        # k^2 / (nu eps)

    # The full DNS grid, unsampled. The a-posteriori propagation solve in
    # channel.py integrates dU+/dy+ from the wall outwards, and doing that on the
    # 48 evaluation stations would make the answer a quadrature artefact rather
    # than a property of the closure.
    raw_yp: np.ndarray
    raw_y_delta: np.ndarray
    raw_up: np.ndarray
    raw_k: np.ndarray
    raw_eps: np.ndarray

    @property
    def tau_total(self) -> np.ndarray:
        """The exact total stress 1 - y/delta."""
        return 1.0 - self.y_delta

    def sector(self, name: str) -> np.ndarray:
        """Boolean mask selecting a wall-normal sector."""
        if name == "near_wall":
            return self.yp <= NEAR_WALL_MAX
        if name == "buffer":
            # near-wall, but only where the normal components are representable
            return (self.yp >= NORMAL_MIN_YP) & (self.yp <= NEAR_WALL_MAX)
        if name == "log":
            return (self.yp >= LOG_MIN) & (self.yp <= LOG_MAX_FRAC * self.re_tau)
        if name == "outer":
            return self.yp > LOG_MAX_FRAC * self.re_tau
        if name == "all":
            return np.ones_like(self.yp, dtype=bool)
        raise KeyError(f"unknown sector {name!r}")


def _header_scalar(text: str, key: str) -> float:
    """Pull `key = value` out of the '%'-commented DNS file header.

    The match is anchored to the end of the line and the LAST hit wins: the
    header quotes the source paper's title, "... turbulent channel flow up to
    Re_tau = 5200," before the parameter block, and a naive search returns 5200
    for every case -- which silently resamples all five cases onto the Re_tau =
    5200 stations."""
    hits = re.findall(rf"^%.*\b{key}\s*=\s*([-+0-9.eE]+)\s*$", text, re.MULTILINE)
    if not hits:
        raise ValueError(f"{key} not found in DNS header")
    return float(hits[-1])


def _stations(re_tau: float) -> np.ndarray:
    return np.geomspace(Y_MIN, Y_MAX_FRAC * re_tau, N_STATIONS)


@lru_cache(maxsize=None)
def load_case(re_tau: int) -> ChannelCase:
    """Load and resample one DNS case. Cached: the files are read once."""
    tag = f"{re_tau:04d}"
    mean_path = DATA_DIR / f"LM_Channel_{tag}_mean_prof.dat"
    fluc_path = DATA_DIR / f"LM_Channel_{tag}_vel_fluc_prof.dat"
    bud_path = DATA_DIR / f"LM_Channel_{tag}_RSTE_k_prof.dat"
    for p in (mean_path, fluc_path, bud_path):
        if not p.exists():
            raise FileNotFoundError(
                f"missing DNS file {p}. Fetch the Lee-Moser channel profiles into "
                f"{DATA_DIR} (see this module's docstring for the source URL)."
            )

    head = mean_path.read_text(errors="replace")
    nu = _header_scalar(head, "nu")
    u_tau = _header_scalar(head, "u_tau")
    re_tau_exact = _header_scalar(head, "Re_tau")

    mean = np.loadtxt(mean_path, comments="%")
    fluc = np.loadtxt(fluc_path, comments="%")
    bud = np.loadtxt(bud_path, comments="%")
    if not (np.allclose(mean[:, 1], fluc[:, 1]) and np.allclose(mean[:, 1], bud[:, 1])):
        raise ValueError(f"Re_tau={re_tau}: the three DNS files disagree on the y grid")

    yp_raw = mean[:, 1]
    yp = _stations(re_tau_exact)

    def at(col: np.ndarray) -> np.ndarray:
        return np.interp(yp, yp_raw, col)

    y_delta = at(mean[:, 0])
    up, dudy = at(mean[:, 2]), at(mean[:, 3])
    uu, vv, ww, uv = at(fluc[:, 2]), at(fluc[:, 3]), at(fluc[:, 4]), at(fluc[:, 5])
    k = at(fluc[:, 8])
    eps = at(bud[:, 7])

    n = yp.size
    rey = np.zeros((n, 3, 3))
    rey[:, 0, 0], rey[:, 1, 1], rey[:, 2, 2] = uu, vv, ww
    rey[:, 0, 1] = rey[:, 1, 0] = uv
    b = rey / (2.0 * k[:, None, None]) - np.eye(3) / 3.0

    tscale = k / eps
    return ChannelCase(
        re_tau=re_tau_exact, nu=nu, u_tau=u_tau, yp=yp, y_delta=y_delta,
        up=up, dudy=dudy, k=k, eps=eps, uu=uu, vv=vv, ww=ww, uv=uv, b=b,
        sigma=tscale * dudy, re_t=k ** 2 / eps,
        raw_yp=yp_raw, raw_y_delta=mean[:, 0], raw_up=mean[:, 2],
        raw_k=fluc[:, 8], raw_eps=bud[:, 7],
    )


def strain_rotation(sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised strain and rotation tensors S*, W* for parallel shear flow,
    given the shear parameter sigma = (k/eps) dU/dy. Shapes (N, 3, 3)."""
    n = np.asarray(sigma).size
    s = np.zeros((n, 3, 3))
    w = np.zeros((n, 3, 3))
    half = 0.5 * np.asarray(sigma, dtype=float)
    s[:, 0, 1] = s[:, 1, 0] = half
    w[:, 0, 1] = half
    w[:, 1, 0] = -half
    return s, w


def train_cases() -> list[ChannelCase]:
    return [load_case(r) for r in TRAIN_CASES]


def held_out_cases() -> list[ChannelCase]:
    return [load_case(r) for r in HELD_OUT_CASES]


# ── self-test ────────────────────────────────────────────────────────────────

def _self_test() -> None:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"[test] {label}: {'OK' if cond else 'FAIL'}  {detail}")

    for re_tau in ALL_CASES:
        c = load_case(re_tau)
        check(f"Re_tau={re_tau} loads", c.yp.size == N_STATIONS,
              f"nu={c.nu:.2e} u_tau={c.u_tau:.5f} Re_tau={c.re_tau:.1f}")

        # 1) The exact momentum identity: total stress is linear in y.
        resid = np.abs(c.dudy - c.uv - c.tau_total).max()
        check(f"  momentum identity Re_tau={re_tau}", resid < 5e-3, f"max resid={resid:.2e}")

        # 2) b is trace-free by construction, and realizable (Lumley):
        #    every eigenvalue in [-1/3, 2/3].
        tr = np.abs(np.trace(c.b, axis1=1, axis2=2)).max()
        eig = np.linalg.eigvalsh(c.b)
        check(f"  b trace-free Re_tau={re_tau}", tr < 1e-12, f"max|tr b|={tr:.1e}")
        check(f"  b realizable Re_tau={re_tau}",
              eig.min() > -1 / 3 - 1e-9 and eig.max() < 2 / 3 + 1e-9,
              f"eig in [{eig.min():.3f}, {eig.max():.3f}]")

        # 3) k and eps are positive on every station (they divide).
        check(f"  k,eps > 0 Re_tau={re_tau}", c.k.min() > 0 and c.eps.min() > 0,
              f"min k={c.k.min():.3e} min eps={c.eps.min():.3e}")

    # 4) THE ANCHOR, read straight off the data. In the log layer the flow is in
    #    local equilibrium (P = eps), where the linear eddy-viscosity model reads
    #    b12 = -C_mu sigma / 2. The effective C_mu the DNS actually implies is
    #    0.073 ... 0.045 over Re_tau = 550 ... 5200 -- NOT the textbook 0.09, and
    #    not a constant. Both facts are load-bearing (see docstring), so they are
    #    pinned here rather than left to a tolerance argument later.
    cmus = {}
    for re_tau in (550, 1000, 2000, 5200):
        c = load_case(re_tau)
        m = c.sector("log")
        cmus[re_tau] = float((-2.0 * c.b[m, 0, 1] / c.sigma[m]).mean())
        check(f"  C_mu from DNS log layer Re_tau={re_tau}",
              0.04 < cmus[re_tau] < 0.08,
              f"C_mu = {cmus[re_tau]:.4f}, -uv/k = {(-c.uv[m] / c.k[m]).mean():.3f}, "
              f"sigma = {c.sigma[m].mean():.2f}")
    # The drift is monotone and ~40% end to end: no single constant fits all Re,
    # which is exactly why Re_t is in the closure alphabet and why the anchor
    # gate must be loose enough for a constant-coefficient model to clear it.
    check("  effective C_mu drifts with Re (no universal constant)",
          cmus[550] > cmus[1000] > cmus[2000] > cmus[5200]
          and cmus[550] / cmus[5200] > 1.4,
          f"{cmus[550]:.4f} -> {cmus[5200]:.4f} (ratio {cmus[550] / cmus[5200]:.2f})")

    # 5) The frontier, equally read off the data: the linear model predicts
    #    b11 = b22 = b33 = 0, and the DNS says otherwise by a wide margin.
    c = load_case(1000)
    m = c.sector("log")
    check("  normal anisotropy is NOT zero (the frontier)",
          np.abs(c.b[m, 0, 0]).mean() > 0.1,
          f"<b11>={c.b[m, 0, 0].mean():+.3f} <b22>={c.b[m, 1, 1].mean():+.3f} "
          f"<b33>={c.b[m, 2, 2].mean():+.3f}")

    # 6) Local equilibrium really does hold in the log layer (it is the premise
    #    of check 4): production/dissipation ~ 1.
    for re_tau in (1000, 5200):
        c = load_case(re_tau)
        m = c.sector("log")
        prod = -c.uv[m] * c.dudy[m]
        ratio = (prod / c.eps[m]).mean()
        check(f"  P/eps in log layer Re_tau={re_tau}", 0.85 < ratio < 1.15,
              f"P/eps = {ratio:.3f}")

    print("\n[test] dns.py:", "ALL OK" if ok else "FAILURES PRESENT")


if __name__ == "__main__":
    _self_test()
