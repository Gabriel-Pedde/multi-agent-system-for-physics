"""
The deterministic evaluator: what a proposed closure predicts, and the gates it
has to clear. This module is the ground truth -- no agent ever grades correctness.

TWO KINDS OF MEASUREMENT, and the reason both are here.

  A-PRIORI. Feed the closure the DNS (sigma, Re_t) at each station and compare
  the anisotropy it returns with the DNS anisotropy, component by component. It
  is direct and cheap, and it is exactly what a regression would optimise -- so
  on its own it certifies nothing (closure.py explains why the map is square).

  A-POSTERIORI (the propagation solve). Put the closure back into the mean
  momentum equation and ask what velocity profile comes out. Fully-developed
  channel flow obeys the exact identity

      dU+/dy+ + (-u'v'+) = 1 - y/delta ,

  and with -u'v'+ = -2k b12 = -g1 k (k/eps) dU/dy this becomes, per station, one
  scalar fixed point in D = dU+/dy+:

      D = tau / (1 + nu_t) ,   nu_t = -g1(sigma, Re_t) k (k/eps) ,  sigma = (k/eps) D

  i.e. the familiar eddy viscosity nu_t = C_mu k^2/eps when g1 = -C_mu. k and eps
  are taken FROZEN from the DNS: the hypothesis is an algebraic closure, and
  making it also supply k and eps would grade a two-equation transport model
  instead. That is a real limitation and it is the intended one -- it isolates
  the constitutive relation, and it is why `loglaw` is a weaker gate than it
  looks (see below).

THE DEGENERACY THAT MATTERS. The velocity profile depends on the closure ONLY
through g1: b11, b22, b33 do not enter the momentum equation at all. A closure
can therefore nail U+ -- passing `loglaw` outright -- while predicting the normal
stresses completely wrongly, which is the classical failure of linear
eddy-viscosity models. So `loglaw` must never be read as evidence about the
normal sector, and a champion that passes it while missing `normal_*` has
demonstrated nothing about the frontier: the cheap gate and the informative gate
answer different questions, and only the pair is meaningful.

THE ANCHOR / FRONTIER SPLIT.
  anchor   `shear_log`  -- b12 in the log layer. A linear eddy-viscosity model
                          with a single constant clears this; it is the
                          rediscovery target, and dns.py measures what the data
                          actually implies (C_mu ~ 0.073 ... 0.045, drifting with
                          Re), so the tolerance is set from the data and not from
                          the textbook 0.09.
  frontier `shear_all`  -- b12 including the near-wall sector, where a constant
                          coefficient fails and Re_t dependence is needed.
  frontier `loglaw`     -- the a-posteriori consequence. It is NOT an anchor: a
                          constant C_mu scores 7.0 wall units because it
                          overpredicts the eddy viscosity ~6x through the buffer
                          layer, and clearing it requires the Re_t damping that
                          low-Reynolds-number models supply.
  frontier `normal_log`, `normal_buffer` -- b11 and b22. A linear model predicts
                          identically zero here and the DNS says +0.25/-0.18, so
                          these cannot be cleared without real T2/T3 structure.
                          No seed touches them.

WHAT IS DELIBERATELY NOT GRADED. The normal-stress gates start at y+ = 5
(dns.NORMAL_MIN_YP). Below it the DNS is already at the two-component wall limit
(b22 = -1/3 at y+ = 1) while sigma is only ~0.5, and since T2 and T3 both scale
as sigma^2 no closure on this basis can produce a large anisotropy at small
shear without coefficients diverging like 1/sigma^2 -- which contradicts the
`isotropy` gate outright. The two would be mutually unsatisfiable, so the
sublayer is excluded rather than graded as a failure no hypothesis could avoid.
That exclusion is itself a finding about local algebraic closures, not a
convenience: wall blocking is a nonlocal pressure effect, which is why near-wall
Reynolds-stress models use elliptic relaxation. The shear channel has no such
problem -- T1 is linear in sigma, and b12 -> 0 with sigma as the data does -- so
`shear_all` is graded over every station.

THE FOUR DEFENCES against a curve fit dressed as a closure, all necessary:
  * `parsimony`   -- node budget (closure.MAX_OPS_*), plus a complexity term in
                     the score, so a fit pays for its terms.
  * held-out Re   -- Re_tau = 5200 is evaluated and REPORTED but never scored and
                     never gated, so "fits the training cases" and "extrapolates
                     in Reynolds number" stay separate claims.
  * `realizable`  -- the predicted Reynolds stress must be a physically possible
                     one (b + I/3 positive semi-definite) not only on the data
                     stations but across a (sigma, Re_t) box extending beyond
                     them. A fit has no reason to stay realizable off its data.
  * `isotropy`    -- b -> 0 as sigma -> 0. With no mean shear there is no
                     preferred direction, so the anisotropy must vanish; a
                     polynomial fitted at sigma ~ 4 generally has a constant term
                     and violates it.

SCORING. Lower is better and the order is lexicographic by construction:

    score = (number of gates missed) + r/(1+r)  in  [n_missed, n_missed + 1)

so no amount of residual polish ever overtakes a hypothesis that clears one more
gate, while within a tier the continuous residual r still orders the pool. r is
the mean of log2(1 + x) over the gate residuals x normalised by their own
tolerances, plus the complexity fraction. The compression is what makes the
within-tier ordering usable: `loglaw` is measured in U+ against a loose
tolerance, so a broken velocity profile lands two orders of magnitude outside it
while the anisotropy sectors sit within one, and on a raw mean that single term
takes 85% of r and -- through the saturating r/(1+r) -- squeezes every other
sector below the plateau detector's atol. `checks` (finiteness, solve
convergence, realizability on the data) are admissibility, not gates -- counting
them would add a constant to every ranked hypothesis.

Run the self-test:  python -m modular_MAS.turb.channel
"""

from __future__ import annotations

import numpy as np

from . import closure as cl
from .dns import (HELD_OUT_CASES, TRAIN_CASES, ChannelCase, load_case)

# ── tolerances (calibrated in _calibrate(); see the self-test output) ─────────
# Anisotropy tolerances are absolute RMS on dimensionless b components, which are
# themselves O(0.1-0.3); a relative measure would blow up where a component
# crosses zero.
# Every value below is READ OFF the calibration table printed by _calibrate(),
# not chosen a priori: each sits between what the reference closure for that
# sector achieves and what the naive model achieves, so every gate is both
# passable and discriminating. Re-run _calibrate() after touching the physics.
TOL_SHEAR_LOG = 0.035        # anchor. best single constant (C_mu=0.057) -> 0.029;
#                              the textbook C_mu = 0.09 -> 0.069, and fails.
TOL_SHEAR_ALL = 0.045        # frontier. best constant -> 0.074 (fails); best
#                              Re_t-damped ramp -> 0.041 (passes).
TOL_NORMAL_LOG = 0.030       # frontier. a linear eddy-viscosity model predicts 0
#                              and scores 0.22. Tightened from 0.045, which the
#                              BEST CONSTANT pair clears: the optimum over all
#                              (g2,g3) constants is -0.025/+0.025 at 0.0394, so
#                              the gate was passable with no sigma-dependence at
#                              all -- and reachable in closed form from the
#                              primer, since b = g2 T2 + g3 T3 inverts at one
#                              representative sigma. At 0.030 that pair fails and
#                              the gate demands real T2/T3 structure, which is
#                              what it is for; the witness sits at 0.0217, so it
#                              stays satisfiable with margin.
TOL_NORMAL_BUF = 0.045       # frontier, buffer layer only (see dns.NORMAL_MIN_YP).
TOL_LOGLAW = 2.80            # RMS deviation in U+ (wall units). NOT a tight gate,
#                              and deliberately so: the oracle (exact DNS eddy
#                              viscosity through the same solve) reaches 0.017,
#                              but the best closure expressible in (sigma, Re_t)
#                              floors at 2.31 -- a global search over a
#                              four-parameter family converges there and drives
#                              the shear dependence to zero. That gap is the
#                              intrinsic ambiguity of this feature space: across
#                              Reynolds numbers, (sigma, Re_t) fixes the required
#                              g1 only to ~20%. A constant C_mu scores 7.0, so the
#                              gate still separates "carries Re_t damping" from
#                              "does not" -- which is what it is for.
TOL_ISOTROPY = 1e-3          # max |b| at sigma -> 0
REALIZ_TOL = 1e-9            # slack on the PSD condition

# The off-data realizability box. The stations span sigma in [0.5, 18.2] and Re_t
# in [0.07, 3e3], and the box covers that with a margin in every direction so the
# check probes the gaps and the edges rather than re-testing the training points.
# The sigma ceiling is deliberately NOT pushed far beyond the data: at sigma = 30
# even a textbook linear model is unrealizable (b12 = -C_mu sigma/2 leaves the
# admissible range), so a wider box would gate on shear-limiting behaviour that
# no channel measurement can inform -- turning a physics check into a demand for
# extrapolation physics.
REALIZ_SIGMA = (1e-3, 20.0)
REALIZ_RET = (1e-2, 1e5)
REALIZ_N = 48

# Propagation solve.
PROP_Y0 = 0.3                # start of the integration (U+ = y+ to 3e-5 here)
PROP_MAX_IT = 80             # bisection steps (60 already reaches machine precision)
PROP_SCAN = 129              # trial gradients scanned to bracket the FIRST root
PROP_TOL = 1e-11

GATE_NAMES = ("isotropy", "realizable_offdata", "shear_log", "shear_all",
              "normal_log", "normal_buffer", "loglaw", "parsimony")


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


# ── the two measurements ─────────────────────────────────────────────────────

def _apriori(case: ChannelCase, fns: dict) -> dict | None:
    """Per-sector RMS error of the predicted anisotropy against the DNS."""
    b = cl.anisotropy(fns, case.sigma, case.re_t)
    if b is None:
        return None
    out = {}
    for sector in ("near_wall", "buffer", "log", "outer", "all"):
        m = case.sector(sector)
        if not m.any():
            continue
        out[f"shear_{sector}"] = _rms(b[m, 0, 1] - case.b[m, 0, 1])
        out[f"normal_{sector}"] = _rms(np.concatenate(
            [b[m, 0, 0] - case.b[m, 0, 0], b[m, 1, 1] - case.b[m, 1, 1]]))
    # Realizability on the data stations themselves (an admissibility check).
    eig = np.linalg.eigvalsh(b + np.eye(3) / 3.0)
    out["min_eig_data"] = float(eig.min())
    return out


def _propagate(case: ChannelCase, fns: dict) -> dict:
    """A-posteriori solve: integrate dU+/dy+ from the closure and compare U+.

    Returns {"ok", "rms_du", "note"}; `ok` False means the closure does not
    define a usable eddy viscosity for this flow (no convergent fixed point, or
    a negative total viscosity), which is an admissibility failure rather than a
    large residual."""
    sel = (case.raw_yp >= PROP_Y0) & (case.raw_yp <= 0.9 * case.re_tau)
    y = case.raw_yp[sel]
    k = case.raw_k[sel]
    eps = case.raw_eps[sel]
    tau = 1.0 - case.raw_y_delta[sel]
    tscale = k / eps
    ret = k ** 2 / eps

    # Solve F(D) = D (1 + nu_t(D)) - tau = 0 for the velocity gradient at each
    # station. A fixed-point iteration D <- tau/(1+nu_t(D)) is NOT usable here: a
    # shear-limited g1 shrinks nu_t as D grows, which is positive feedback, and it
    # diverged on exactly the shear-limited forms the search should be able to
    # propose.
    #
    # `d` may be either (N,) -- one value per station -- or (N, M), a scan of M
    # trial gradients per station; the station arrays are reshaped to broadcast
    # against whichever is passed.
    def residual(d: np.ndarray) -> np.ndarray | None:
        d = np.asarray(d, dtype=float)
        shape = (-1,) + (1,) * (d.ndim - 1)
        ts, rt, kk, tu = (a.reshape(shape) for a in (tscale, ret, k, tau))
        try:
            g1 = np.asarray(fns["g1"](ts * d, np.broadcast_to(rt, d.shape)), dtype=float)
        except Exception:                # noqa: BLE001 - domain error in the DSL
            return None
        nu_t = -np.broadcast_to(g1, d.shape) * kk * ts
        if not np.isfinite(nu_t).all():
            return None
        return d * (1.0 + nu_t) - tu

    f_hi = residual(tau.copy())
    if f_hi is None:
        return {"ok": False, "rms_du": float("inf"), "note": "g1 domain error / non-finite"}
    if np.any(f_hi < -1e-12):
        # F(tau) < 0 means nu_t < 0 there: an anti-diffusive closure, for which
        # the channel has no physical solution at all.
        return {"ok": False, "rms_du": float("inf"),
                "note": "negative eddy viscosity (no physical root)"}

    # F need not be monotonic: a shear-limited coefficient shrinks nu_t as D
    # grows, which can give three roots. Plain bisection on (0, tau] then lands
    # on whichever root the sign test happens to bracket -- it was selecting a
    # spurious large-D root for exactly the shear-limited forms the search should
    # be able to propose, and reporting a 289 wall-unit error for a sane closure.
    # The physical branch is the one continuously connected to the laminar state,
    # so scan from below and bracket the FIRST sign change.
    frac = np.linspace(0.0, 1.0, PROP_SCAN)[None, :]
    grid = tau[:, None] * frac                                   # (N, M)
    fg = residual(grid)
    if fg is None:
        return {"ok": False, "rms_du": float("inf"), "note": "g1 domain error / non-finite"}
    sign_change = (fg[:, :-1] < 0.0) & (fg[:, 1:] >= 0.0)
    has = sign_change.any(axis=1)
    if not has.all():
        return {"ok": False, "rms_du": float("inf"),
                "note": "no physical root for dU/dy in (0, tau]"}
    first = np.argmax(sign_change, axis=1)
    rows = np.arange(grid.shape[0])
    lo, hi = grid[rows, first], grid[rows, first + 1]

    # A closure whose eddy viscosity falls with the shear makes D(1 + nu_t(D))
    # non-monotone, so the momentum equation can have three solutions at a
    # station. Selecting the FIRST is not arbitrary: the extra roots sit far
    # above the physical branch (at y+ = 400 the roots are 0.010 and 0.490
    # against a DNS gradient of 0.0076), and taking the lowest is the
    # continuation from the laminar state, verified station by station against
    # the DNS. So the residual stays meaningful. It is still worth reporting: a
    # non-monotone stress-strain relation is a modelling concern in its own
    # right, and where the low branch ceases to EXIST -- which is what a
    # too-strong limiter does -- the profile jumps and the residual explodes for
    # a reason no other number explains.
    n_multi = int((sign_change.sum(axis=1) > 1).sum())

    for _ in range(PROP_MAX_IT):
        mid = 0.5 * (lo + hi)
        f_mid = residual(mid)
        if f_mid is None:
            return {"ok": False, "rms_du": float("inf"), "note": "g1 domain error / non-finite"}
        neg = f_mid < 0.0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
        if np.max(hi - lo) < PROP_TOL * max(1.0, float(np.max(tau))):
            break
    d = 0.5 * (lo + hi)
    if not np.isfinite(d).all() or np.any(d <= 0.0):
        return {"ok": False, "rms_du": float("inf"), "note": "non-positive velocity gradient"}

    # U+ from the wall: U+ = y+ holds to 3e-5 at PROP_Y0, so no DNS value is used
    # as the initial condition (that would leak the answer into the prediction).
    # The initial condition is the exact viscous-sublayer result U+ = y+, valid
    # to 3e-5 at y[0] ~ PROP_Y0. No DNS velocity is used to start the
    # integration -- doing so would hand the prediction part of its answer.
    up = y[0] + np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(y))])
    ref = np.interp(y, case.raw_yp, case.raw_up)
    m = y >= 30.0                        # grade where the closure actually matters
    if not m.any():
        m = np.ones_like(y, dtype=bool)
    note = ("" if n_multi == 0 else
            f"{n_multi} of {len(y)} stations admit MORE THAN ONE dU/dy: the "
            "closure's stress-strain relation is non-monotone. The solver takes "
            "the branch continuous with the laminar state, so the residual is "
            "still meaningful, but where that branch disappears the profile "
            "jumps and the residual becomes large for a structural reason")
    return {"ok": True, "rms_du": _rms(up[m] - ref[m]), "note": note,
            "multi_root": n_multi}


def _realizability_offdata(fns: dict) -> dict:
    """Smallest eigenvalue of b + I/3 over a (sigma, Re_t) box extending past the
    data. Negative means the closure predicts an impossible Reynolds stress."""
    sig = np.geomspace(*REALIZ_SIGMA, REALIZ_N)
    ret = np.geomspace(*REALIZ_RET, REALIZ_N)
    sg, rt = np.meshgrid(sig, ret, indexing="ij")
    b = cl.anisotropy(fns, sg.ravel(), rt.ravel())
    if b is None:
        return {"ok": False, "min_eig": float("-inf"), "worst": None}
    eig = np.linalg.eigvalsh(b + np.eye(3) / 3.0).min(axis=1)
    i = int(np.argmin(eig))
    return {"ok": bool(eig.min() >= -REALIZ_TOL), "min_eig": float(eig.min()),
            "worst": {"sig": float(sg.ravel()[i]), "ret": float(rt.ravel()[i])}}


def _isotropy_limit(fns: dict) -> float:
    """max |b| as sigma -> 0 at several Re_t. With no mean shear there is no
    preferred direction, so every component must vanish."""
    sig = np.full(16, 1e-6)
    ret = np.geomspace(*REALIZ_RET, 16)
    b = cl.anisotropy(fns, sig, ret)
    return float("inf") if b is None else float(np.abs(b).max())


# ── the continuous residual ──────────────────────────────────────────────────

SCORE_PART_NAMES = ("shear_log", "shear_all", "normal_log", "normal_buffer",
                    "loglaw", "ops")


def _score_parts(shear_log: float, shear_all: float, normal_log: float,
                 normal_buf: float, loglaw_rms: float, ops: int) -> list[float]:
    """Each gate quantity in units of its own tolerance, ordered as
    SCORE_PART_NAMES. loglaw is capped because a failed solve reports inf, and
    inf/(1+inf) is nan rather than the 1.0 the score's range depends on."""
    return [shear_log / TOL_SHEAR_LOG, shear_all / TOL_SHEAR_ALL,
            normal_log / TOL_NORMAL_LOG, normal_buf / TOL_NORMAL_BUF,
            min(loglaw_rms / TOL_LOGLAW, 1e6), ops / cl.MAX_OPS_TOTAL]


def _aggregate(parts: list[float]) -> float:
    """Mean of log2(1 + x): 1 at tolerance, and no single blown-out sector can
    take the whole mean. See the note at the call site in evaluate_closure."""
    return float(np.mean([np.log2(1.0 + x) for x in parts]))


# ── the evaluation contract ──────────────────────────────────────────────────

def evaluate_closure(spec: dict, constants: dict | None = None) -> dict:
    """Full deterministic evaluation of one closure (core.problem contract)."""
    constants = constants or {}
    tol = constants.get("tol")
    scale = 1.0 if tol is None else float(tol)      # --tol scales every tolerance

    def _failed(error: str, checks: dict | None = None) -> dict:
        """A failed evaluation still has to satisfy the shape every consumer
        expects -- brief(), scan_view() and the prompt views index `residuals`
        unconditionally, and an early return without it raised KeyError instead
        of degrading."""
        return {"ok": False, "error": error, "score": float("inf"), "passed": False,
                "gates": {g: False for g in GATE_NAMES}, "checks": checks or {},
                "residuals": {k: float("inf") for k in
                              ("shear_log", "shear_all", "normal_log", "normal_buffer",
                               "loglaw", "isotropy", "min_eig_offdata", "ops")},
                "transfers": False, "held_out_gates": {},
                "realizability_worst": None, "held_out": {}, "notes": [error]}

    fns, err = cl.compile_spec(spec)
    if fns is None:
        return _failed(err)

    ops = cl.spec_ops(spec)
    checks: dict[str, bool] = {}
    notes: list[str] = []

    # A-priori on the training cases, averaged over cases.
    per_case, finite = {}, True
    for re_tau in TRAIN_CASES:
        res = _apriori(load_case(re_tau), fns)
        if res is None:
            finite = False
            break
        per_case[re_tau] = res
    checks["finite"] = finite
    if not finite:
        return _failed("closure produced non-finite anisotropy", checks)

    def avg(key: str) -> float:
        return float(np.mean([per_case[r][key] for r in TRAIN_CASES]))

    shear_log, shear_all = avg("shear_log"), avg("shear_all")
    normal_log, normal_buf = avg("normal_log"), avg("normal_buffer")
    checks["realizable_data"] = bool(min(per_case[r]["min_eig_data"]
                                         for r in TRAIN_CASES) >= -REALIZ_TOL)

    # A-posteriori on the training cases.
    prop = {r: _propagate(load_case(r), fns) for r in TRAIN_CASES}
    checks["solve_ok"] = all(p["ok"] for p in prop.values())
    loglaw_rms = (float(np.mean([prop[r]["rms_du"] for r in TRAIN_CASES]))
                  if checks["solve_ok"] else float("inf"))
    for r, p in prop.items():
        if p.get("note"):
            notes.append(f"Re_tau={r}: {p['note']}")

    realiz = _realizability_offdata(fns)
    iso = _isotropy_limit(fns)

    gates = {
        "isotropy": iso <= TOL_ISOTROPY * scale,
        "realizable_offdata": realiz["ok"],
        "shear_log": shear_log <= TOL_SHEAR_LOG * scale,
        "shear_all": shear_all <= TOL_SHEAR_ALL * scale,
        "normal_log": normal_log <= TOL_NORMAL_LOG * scale,
        "normal_buffer": normal_buf <= TOL_NORMAL_BUF * scale,
        "loglaw": loglaw_rms <= TOL_LOGLAW * scale,
        "parsimony": ops <= cl.MAX_OPS_TOTAL,
    }

    # Continuous residual: each gate quantity normalised by its own tolerance,
    # then compressed by log2(1 + x) before averaging. Complexity enters here
    # rather than only as a cap, so two closures that fit equally are separated
    # by cost. log2(1 + x) is 1 exactly at tolerance, so r ~ 1 still means "about
    # at tolerance everywhere" -- but a sector far outside its tolerance can no
    # longer swamp the mean. It used to: `loglaw` is in wall units of U+ against
    # a tolerance of 2.8, so a closure with a broken velocity profile sits at
    # x ~ 90 while the anisotropy sectors sit at x ~ 5, and the raw mean was then
    # 85% loglaw. Since score = missed + r/(1+r) saturates, that left the two
    # normal-stress sectors moving the score by ~1e-3 -- BELOW the plateau
    # detector's absolute atol of 1e-2 (orchestrator.improved), so real progress
    # on a missed gate was recorded as a flat round. See _calibrate()'s
    # sensitivity check, which pins this.
    parts = _score_parts(shear_log, shear_all, normal_log, normal_buf,
                         loglaw_rms, ops)
    r = _aggregate(parts)
    missed = sum(1 for v in gates.values() if not v)
    score = missed + r / (1.0 + r)

    # HELD OUT: computed, reported, never scored and never gated.
    held = {}
    for re_tau in HELD_OUT_CASES:
        c = load_case(re_tau)
        res, p = _apriori(c, fns), _propagate(c, fns)
        if res is not None:
            held[re_tau] = {"shear_log": res["shear_log"], "shear_all": res["shear_all"],
                            "normal_log": res["normal_log"],
                            "normal_buffer": res["normal_buffer"],
                            "loglaw": p["rms_du"] if p["ok"] else None}

    # TRANSFER: the same eight gates applied at the held-out Reynolds number.
    # This is the DISCOVERY bar (turb/problem.py `is_discovery`), and it is
    # deliberately NOT the score and NOT `passed`: `passed` reaches the agents
    # through `scan_view`, so anything derived from Re_tau = 5200 that appears
    # there turns the held-out case into another training target. Measured
    # 2026-08-18: clearing all eight gates on the training Reynolds numbers buys
    # 6/8 at 5200 for a coefficient fit and 7/8 for SOLVABILITY_WITNESS, while
    # the perfect-closure oracle scores 0.0105 there (vs 0.0177 on train) -- so
    # the held-out failure is closure extrapolation, not a harder flow. The
    # Re-independent gates (isotropy, realizable_offdata, parsimony) carry over
    # unchanged; only the five data gates are re-tested.
    held_gates: dict[int, dict[str, bool]] = {
        re_tau: {"shear_log": d["shear_log"] <= TOL_SHEAR_LOG * scale,
                 "shear_all": d["shear_all"] <= TOL_SHEAR_ALL * scale,
                 "normal_log": d["normal_log"] <= TOL_NORMAL_LOG * scale,
                 "normal_buffer": d["normal_buffer"] <= TOL_NORMAL_BUF * scale,
                 "loglaw": d["loglaw"] is not None and d["loglaw"] <= TOL_LOGLAW * scale}
        for re_tau, d in held.items()
    }
    transfers = bool(held_gates) and all(gates.values()) and all(
        all(hg.values()) for hg in held_gates.values())

    return {
        "ok": True,
        "error": "",
        "score": float(score),
        "passed": all(gates.values()),
        "transfers": transfers,
        "held_out_gates": held_gates,
        "gates": gates,
        "checks": checks,
        "residuals": {"shear_log": shear_log, "shear_all": shear_all,
                      "normal_log": normal_log, "normal_buffer": normal_buf,
                      "loglaw": loglaw_rms, "isotropy": iso,
                      "multi_root_stations": max((prop[r].get("multi_root", 0)
                                                  for r in TRAIN_CASES), default=0),
                      "min_eig_offdata": realiz["min_eig"], "ops": ops},
        "realizability_worst": realiz["worst"],
        "held_out": held,
        "notes": notes,
    }


def fingerprint(spec: dict) -> np.ndarray | None:
    """Numerical equivalence: the anisotropy predicted on the training stations.
    Two specs written differently that predict the same stresses are the same
    closure."""
    fns, err = cl.compile_spec(spec)
    if fns is None:
        return None
    parts = []
    for re_tau in TRAIN_CASES:
        c = load_case(re_tau)
        b = cl.anisotropy(fns, c.sigma, c.re_t)
        if b is None:
            return None
        parts.append(cl.fingerprint_of(b))
    fp = np.concatenate(parts)
    return fp if np.isfinite(fp).all() else None


# ── reference closures, for calibration and for the self-test ────────────────
# These are LITERATURE MODELS used to calibrate tolerances and to prove the gates
# behave. They are NOT seeds -- turb/seeds.py must not contain them, or the
# rediscovery target would be sitting in the round-0 pool.

REFERENCE_CLOSURES = {
    # Linear eddy-viscosity (Boussinesq) at the textbook constant.
    "linear_cmu_009": {"g1": "-0.09", "g2": "0", "g3": "0"},
    # The same, at the constant the channel data actually implies (dns.py).
    "linear_cmu_006": {"g1": "-0.06", "g2": "0", "g3": "0"},
    # A shear-limited coefficient of the kind used in realizable k-eps and SST:
    # C_mu falls as the shear parameter grows.
    "shear_limited": {"g1": "-0.09/(1+0.02*sig**2)", "g2": "0", "g3": "0"},
    # A low-Reynolds-number damped coefficient: the shape that clears `loglaw`.
    "ret_damped": {"g1": "-0.0476*ret/(ret+121)", "g2": "0", "g3": "0"},
    # Quadratic: the cheapest form with any normal-stress content at all. The
    # coefficients are the log-layer values of the exact station-by-station solve
    # (per_station_best), i.e. what the data asks for, not a textbook model.
    "quadratic": {"g1": "-0.057", "g2": "-0.025", "g3": "0.025"},
}


# THE SOLVABILITY WITNESS. A closure that clears all eight gates, found by direct
# numerical optimisation over a parametric family while this evaluator was being
# calibrated. Its only job is to prove the benchmark HAS a solution: a gate set
# nothing can satisfy is the worst failure available here, and it is invisible
# until a campaign has burned its whole budget. _self_test asserts this still
# passes, so any later change to a tolerance, a sector or the solver that makes
# the problem unsolvable fails the test suite instead of a campaign.
#
# It is NOT a seed and must never become one -- turb/seeds.py has no access to it.
# It is also not "the answer": it is one point that satisfies the gates, found by
# fitting rather than by reasoning, and its held-out loglaw (6.49 against 2.62 on
# the training cases) shows it does not extrapolate in Reynolds number. Beating
# it on the held-out case is exactly the open problem.
SOLVABILITY_WITNESS = {
    "g1": "-0.069946*(ret/(ret+78.803))**2/(1+0.0050124*sig**2)",
    "g2": "-0.056344/(1+0.069021*sig**2)",
    "g3": "0.049944/(1+0.029204*sig**2)",
}


def per_station_best(case: ChannelCase) -> dict:
    """The exact station-by-station solve for (g1,g2,g3). Not a closure -- it is
    the unreachable lower bound on a-priori error, and its existence is the
    degeneracy warning made concrete (closure.py test 5)."""
    tens = cl.visible_basis(case.sigma)
    comp = [(0, 1), (0, 0), (1, 1)]
    amat = np.stack([[t[:, i, j] for t in tens] for i, j in comp])
    rhs = np.stack([case.b[:, i, j] for i, j in comp])
    g = np.linalg.solve(np.moveaxis(amat, 2, 0), np.moveaxis(rhs, 1, 0)[..., None])
    return {"g1": g[:, 0, 0], "g2": g[:, 1, 0], "g3": g[:, 2, 0]}


def _calibrate() -> None:
    """Print the gate quantities for the reference closures, so the tolerances
    above can be read off measured behaviour instead of guessed."""
    print("\n--- calibration: gate quantities for reference closures ---")
    hdr = (f"{'closure':<18}{'shear_log':>10}{'shear_all':>10}{'norm_log':>10}"
           f"{'norm_buf':>10}{'loglaw':>9}{'ops':>5}  gates")
    print(hdr)
    for name, spec in REFERENCE_CLOSURES.items():
        ev = evaluate_closure(spec)
        d = ev["residuals"]
        missed = [g for g, v in ev["gates"].items() if not v]
        print(f"{name:<18}{d['shear_log']:>10.4f}{d['shear_all']:>10.4f}"
              f"{d['normal_log']:>10.4f}{d['normal_buffer']:>10.4f}"
              f"{d['loglaw']:>9.3f}{d['ops']:>5}  "
              f"{sum(ev['gates'].values())}/{len(ev['gates'])} "
              f"missed={missed}")

    print("\n--- the per-station exact solve (unreachable lower bound) ---")
    for re_tau in TRAIN_CASES:
        c = load_case(re_tau)
        g = per_station_best(c)
        m = c.sector("log")
        print(f"Re_tau={re_tau}: g1 log-mean={g['g1'][m].mean():+.4f} "
              f"(range {g['g1'].min():+.3f}..{g['g1'].max():+.3f})  "
              f"g2 log-mean={g['g2'][m].mean():+.5f}  g3 log-mean={g['g3'][m].mean():+.5f}")


def _self_test() -> None:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"[test] {label}: {'OK' if cond else 'FAIL'}  {detail}")

    _calibrate()
    print()

    # 1) The anchor is REACHABLE by the thing it is meant to anchor: a single
    #    constant clears shear_log. If it did not, the rediscovery target would
    #    not be rediscoverable and the benchmark would be broken.
    ev = evaluate_closure(REFERENCE_CLOSURES["linear_cmu_006"])
    check("linear EVM clears the anchor gate shear_log",
          ev["gates"]["shear_log"], f"shear_log={ev['residuals']['shear_log']:.4f}")
    #    ...and the textbook constant does NOT, because the channel data implies a
    #    lower effective C_mu (dns.py). The anchor is the data's value, not 0.09.
    ev9 = evaluate_closure(REFERENCE_CLOSURES["linear_cmu_009"])
    check("C_mu = 0.09 does not clear it (anchor is the data's value)",
          not ev9["gates"]["shear_log"], f"shear_log={ev9['residuals']['shear_log']:.4f}")
    #    loglaw is a FRONTIER gate: a constant coefficient cannot clear it, and a
    #    Re_t-damped one can. That pair is what the gate is for.
    dam = evaluate_closure(REFERENCE_CLOSURES["ret_damped"])
    check("loglaw separates constant C_mu from Re_t damping",
          not ev["gates"]["loglaw"] and dam["gates"]["loglaw"],
          f"constant -> {ev['residuals']['loglaw']:.2f}, "
          f"damped -> {dam['residuals']['loglaw']:.2f}, tol={TOL_LOGLAW}")

    # 2) ...and it FAILS the frontier, because it predicts zero normal anisotropy.
    check("linear EVM fails the normal-stress gates",
          not ev["gates"]["normal_log"] and not ev["gates"]["normal_buffer"],
          f"normal_log={ev['residuals']['normal_log']:.4f} "
          f"normal_buffer={ev['residuals']['normal_buffer']:.4f}")

    # 3) THE DEGENERACY, in executable form: the velocity profile is blind to the
    #    normal sector. Changing g2/g3 arbitrarily must not move loglaw at all.
    a = evaluate_closure({"g1": "-0.06", "g2": "0", "g3": "0"})
    b = evaluate_closure({"g1": "-0.06", "g2": "0.02", "g3": "-0.05"})
    check("loglaw is blind to g2/g3 (documented degeneracy)",
          abs(a["residuals"]["loglaw"] - b["residuals"]["loglaw"]) < 1e-12,
          f"{a['residuals']['loglaw']:.6f} vs {b['residuals']['loglaw']:.6f}")

    # 4) An unphysical closure (negative eddy viscosity) is inadmissible, not
    #    merely poor.
    bad = evaluate_closure({"g1": "+0.5", "g2": "0", "g3": "0"})
    check("positive g1 is caught by the propagation solve",
          not bad["checks"]["solve_ok"], f"notes={bad['notes']}")

    # 5) Realizability catches a closure that fits nothing physical.
    wild = evaluate_closure({"g1": "-0.09", "g2": "0.5", "g3": "0"})
    check("off-data realizability rejects a wild normal closure",
          not wild["gates"]["realizable_offdata"],
          f"min_eig={wild['residuals']['min_eig_offdata']:.3f} "
          f"at {wild['realizability_worst']}")

    # 6) The isotropy limit rejects a closure with a constant term in b.
    #    g3 = c/sig**2 makes T3's sigma^2 cancel, leaving b finite at zero shear.
    const = evaluate_closure({"g1": "-0.06", "g2": "0", "g3": "0.3/sig**2"})
    check("isotropy limit rejects a shear-independent anisotropy",
          not const["gates"]["isotropy"], f"iso={const['residuals']['isotropy']:.3e}")

    # 7) Scoring really is lexicographic: more gates always beats lower residual.
    #    The pair must differ in gate COUNT or the comparison says nothing:
    #    `quadratic` used to be the partner and stopped being one when
    #    TOL_NORMAL_LOG was tightened to 0.030 (it now misses normal_log too),
    #    which silently skipped this check rather than failing it.
    good_r = evaluate_closure({"g1": "-0.06", "g2": "0", "g3": "0"})
    quad = evaluate_closure(REFERENCE_CLOSURES["shear_limited"])
    n_g, n_q = (sum(1 for v in good_r["gates"].values() if not v),
                sum(1 for v in quad["gates"].values() if not v))
    check("the lexicographic-order pair differs in gates missed", n_g != n_q,
          f"missed {n_g} vs {n_q}")
    if n_g != n_q:
        lo, hi = (good_r, quad) if n_g < n_q else (quad, good_r)
        check("score is lexicographic in gates missed", lo["score"] < hi["score"],
              f"{lo['score']:.4f} < {hi['score']:.4f}")
    check("score sits in [missed, missed+1)",
          n_g <= good_r["score"] < n_g + 1, f"score={good_r['score']:.4f}, missed={n_g}")

    # 7b) EVERY sector is visible to the plateau detector, even beside a sector
    #     that is two orders of magnitude outside its own tolerance. One campaign
    #     ran ten rounds with a champion at loglaw = 246 (88x
    #     tolerance) against normals at ~5x: on the raw mean that one term took
    #     85% of r, and since r/(1+r) saturates at r ~ 16, halving either normal
    #     sector moved the score by ~1e-3 -- under orchestrator.improved's atol
    #     of 1e-2, so genuine progress on a MISSED gate was logged as flat.
    #     The invariant is about sectors OUTSIDE their tolerance -- a missed
    #     gate is what a round has to be able to show progress on. Polishing a
    #     sector already inside tolerance is not progress the detector wants.
    ATOL = 1e-2                     # orchestrator.PLATEAU_ATOL
    blown = _score_parts(0.0177, 0.0372, 0.2206, 0.3971, 245.69, 13)
    base = _aggregate(blown)
    base_s = base / (1.0 + base)
    for i, nm in enumerate(SCORE_PART_NAMES):
        if blown[i] <= 1.0:                     # that sector already passes
            continue
        half = list(blown)
        half[i] *= 0.5
        h = _aggregate(half)
        check(f"halving the missed sector {nm} clears the plateau atol",
              base_s - h / (1.0 + h) > ATOL,
              f"delta={base_s - h / (1.0 + h):.5f} vs atol={ATOL}")

    # 8) Fingerprints identify equivalent specs and separate distinct ones.
    f1, f2 = fingerprint({"g1": "-0.06", "g2": "0", "g3": "0"}), \
        fingerprint({"g1": "-0.12/2", "g2": "0", "g3": "0"})
    f3 = fingerprint({"g1": "-0.09", "g2": "0", "g3": "0"})
    check("fingerprint identifies equivalent specs", np.allclose(f1, f2), "")
    check("fingerprint separates distinct specs", not np.allclose(f1, f3), "")

    # 9) A malformed spec degrades rather than raising, and still has the shape
    #    every consumer indexes (an early return without `residuals` used to
    #    raise KeyError in the prompt views).
    junk = evaluate_closure({"g1": "yplus", "g2": "0", "g3": "0"})
    check("malformed spec returns ok=False, not an exception",
          not junk["ok"] and junk["score"] == float("inf"), f"error={junk['error']!r}")
    check("failed evaluation still satisfies the result shape",
          all(key in junk for key in ("residuals", "gates", "checks", "held_out", "notes"))
          and set(junk["gates"]) == set(GATE_NAMES),
          f"keys = {sorted(junk)}")

    # 10) THE BENCHMARK IS SOLVABLE. Without this the whole gate set could drift
    #     into being unsatisfiable and nothing would notice until a campaign had
    #     spent its budget failing to find what was not there.
    wit = evaluate_closure(SOLVABILITY_WITNESS)
    missed_w = [g for g, v in wit["gates"].items() if not v]
    check("the solvability witness clears every gate",
          wit["passed"] and wit["score"] < 1.0,
          f"score={wit['score']:.4f} missed={missed_w}")
    #     ...and it does NOT extrapolate: the held-out Reynolds number is a
    #     separate question from the gates, which is the point of holding it out.
    ho = wit["held_out"].get(HELD_OUT_CASES[0], {})
    check("held-out case is reported and is not implied by passing",
          ho.get("loglaw") is not None and ho["loglaw"] > wit["residuals"]["loglaw"],
          f"train loglaw={wit['residuals']['loglaw']:.2f} vs "
          f"held-out={ho.get('loglaw', float('nan')):.2f}")
    #     `transfers` is STRICTLY stronger than `passed`, and the witness is the
    #     standing proof that the gap is real rather than theoretical: it clears
    #     all eight gates on the training Reynolds numbers and misses `loglaw` at
    #     the held-out one. If this ever flips, the discovery bar has been
    #     weakened or 5200 has leaked into the search -- check both.
    hg_w = wit["held_out_gates"].get(HELD_OUT_CASES[0], {})
    check("transfers is strictly stronger than passed",
          wit["passed"] and not wit["transfers"] and not hg_w.get("loglaw", True),
          f"passed={wit['passed']} transfers={wit['transfers']} "
          f"held-out gates={hg_w}")

    print("\n[test] channel.py:", "ALL OK" if ok else "FAILURES PRESENT")


if __name__ == "__main__":
    _self_test()
