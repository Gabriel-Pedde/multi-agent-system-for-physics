"""
The d = 2 BENCHMARK metric: which catalogued classes did a campaign rediscover?

A campaign covers class K when some hypothesis it evaluated (integrable,
non-trivial, d = 2 or general-d) is a family that CONTAINS a generic member of
K up to gauge. The direction matters. The evaluator's forward match tells you
that the hypothesis' sample points lie in K, which is weaker: the XXX point lies
in DLPR class 6 (at a2 = 0) without being a rediscovery of class 6, whose
generic member is not even diagonalisable. So coverage is decided by the
REVERSE test: draw generic members of K and ask the gauge matcher whether the
hypothesis family reproduces them (gauge.match with the hypothesis as the only
"catalogue" family).

Catalogue entries overlap: several DLPR19 difference-form classes are special
cases of CdL23 non-difference models (CdL23 sec. 4.2 says so, and the matcher
agrees). The report therefore also lists, per class, which other entries
contain it, so "k of 20 entries" can be read against the number of maximal
classes.

The reverse test cannot undo twists and symmetry fields (gauge.match does not
search them), and the catalogue writes them into its entries, so a textbook
XXZ chain fails it against C2-01. A second column therefore reports coverage
MODULO TWIST (covers_mod_twist): generic points of the hypothesis lie in K and
look like generic members of it (K's generic moduli, at most its symmetry). Fields along a symmetry are quotiented as well, so a textbook
XXZ covers both C2-01 and C2-02 in this column. The headline counts a class
covered by either test.

    python -m modular_MAS.spinchain.coverage output/spinchain_benchmark/campaign_<stamp>
    python -m modular_MAS.spinchain.coverage --overlaps      # catalogue containment only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import catalogue as C
from .gauge import match
from .integrability import moduli, symmetry_algebra


def _contains(container: C.Family, target: C.Family, rng, points: int = 2,
              budget_s: float = 20.0) -> bool:
    """Does `container` reproduce generic members of `target` up to gauge?"""
    for _ in range(points):
        h = target.fn(target.draw(rng))
        if match(h, target.d, fams=[container], budget_s=budget_s).get("cid") is None:
            return False
    return True


def covers(f: C.Family, f_sig: tuple[int, int], K: C.Family, k_sig: tuple[int, int], rng,
           budget_s: float = 20.0) -> bool:
    """Does hypothesis family `f` cover catalogued class `K`? The signature
    prefilter first (a container has at least K's moduli and at most its
    symmetry), then the reverse containment test."""
    if f_sig[0] < k_sig[0] or f_sig[1] > k_sig[1]:
        return False
    return _contains(f, K, rng, budget_s=budget_s)


NEAR_MISS = 1e-6     # a failed match this close is the matcher's tolerance, not a non-member


def covers_mod_twist(f: C.Family, f_sig: tuple[int, int], K: C.Family,
                     k_sig: tuple[int, int], rng, points: int = 2,
                     budget_s: float = 20.0) -> bool:
    """The forward version of `covers`, blind to twists and symmetry fields
    where `covers` is not: gauge.match does not search them, and the catalogue
    carries them in its parametrisation (C2-01 has c1 != c2), so the textbook
    XXZ chain never reproduces a generic member of C2-01 although its moduli --
    which DO quotient twists -- are the same.

    Generic points of `f` must lie in K AND look like generic members of K, or
    a special point in the closure of K's orbit counts: XXX lies in DLPR class
    6 at a2 = 0, and class 6 has 0 generic moduli, so a moduli bound alone does
    not exclude it. A special point has more symmetry than the generic member
    (XXX: su(2)), so `f` needs K's generic moduli and at most its symmetry.
    Jordan structure would separate more, but integrability.jordan_defect is
    not usable for it: it reads a spurious defect of 1 on the diagonalisable
    XXZ chain at 6 of 40 random points (degenerate eigenvalues), and its value
    on defective classes drifts from point to point (2-4 on C2-12).

    The matcher also misses generic members of a class on themselves (C2-03
    and C2-09 at about half their points), and those misses are NEAR misses:
    the fit converges to 1e-10..2e-9, just above gauge.TOL_MATCH, where a
    non-member comes back at best_res = inf (spectral prefilter) or O(1). So a
    far miss ends the test at once, and only near misses are redrawn, up to
    4*points draws for `points` hits (~3.5% false negatives at a 50% hit
    rate). A redraw cannot produce a false positive: a hit still needs a fit
    below TOL_MATCH."""
    if f_sig[0] < C.generic_moduli(K.cid) or f_sig[1] > k_sig[1]:
        return False
    hits = 0
    for _ in range(4 * points):
        m = match(f.fn(f.draw(rng)), K.d, fams=[K], budget_s=budget_s)
        if m.get("cid") is not None:
            hits += 1
            if hits == points:
                return True
        elif not m.get("best_res", np.inf) < NEAR_MISS:
            return False
    return False


def _signature(fam: C.Family, rng) -> tuple[int, int]:
    p = fam.draw(rng)
    h = fam.fn(p)
    return (moduli(fam.fn, p, fam.d) if fam.n else 0), symmetry_algebra(h, fam.d).shape[1]


def catalogue_overlaps(d: int = 2, budget_s: float = 20.0) -> dict[str, list[str]]:
    """For each entry, the other entries that contain it."""
    rng = np.random.default_rng(1)
    fams = C.families(d)
    sig = {f.cid: _signature(f, rng) for f in fams}
    out = {f.cid: [] for f in fams}
    for t in fams:
        for c in fams:
            if c.cid == t.cid:
                continue
            # a container has at least the target's moduli and at most its symmetry
            if sig[c.cid][0] < sig[t.cid][0] or sig[c.cid][1] > sig[t.cid][1]:
                continue
            # one generic point: this table documents the catalogue, it grades nothing
            if _contains(c, t, rng, points=1, budget_s=budget_s):
                out[t.cid].append(c.cid)
        print(f"{t.cid}  {t.name:44s} contained in: {out[t.cid] or '-'}", flush=True)
    return out


def campaign_hypotheses(directory: Path, d: int = 2) -> list[dict]:
    seen = {}
    for f in sorted(Path(directory).glob("round_*.json")):
        payload = json.loads(f.read_text())
        for h in payload.get("pool", []):
            seen[h["id"]] = h
    out = []
    for h in seen.values():
        ev = h.get("evaluation") or {}
        g = ev.get("gates") or {}
        if not (ev.get("ok") and g.get("integrable") and g.get("nontrivial")):
            continue
        if (h.get("spec") or {}).get("dim") not in (str(d), "any"):
            continue
        out.append(h)
    # one entry per distinct family
    uniq = {}
    for h in out:
        s = h["spec"]
        uniq.setdefault(json.dumps([s.get("h"), s.get("constraints")], sort_keys=True), h)
    return list(uniq.values())


def coverage(directory: Path, budget_s: float = 20.0, d: int = 2) -> dict:
    rng = np.random.default_rng(2)
    hyps = campaign_hypotheses(directory, d)
    fams = []
    for h in hyps:
        s = h["spec"]
        try:
            f = C.Family(f"H:{h['id']}", h.get("family", "?"), d, "campaign",
                         s["h"], constraints=dict(s.get("constraints") or {}))
            f.fn
            fams.append((h, f, _signature(f, rng)))
        except Exception as exc:                    # noqa: BLE001
            print(f"[coverage] skip {h['id']}: {exc}")
    table = {}
    for K in C.families(d):
        k_sig = _signature(K, rng)
        label_first = sorted(fams, key=lambda x: (x[0].get("evaluation", {}).get("match", {})
                                                  .get("class") != K.cid))
        hit = next((h for h, f, f_sig in label_first
                    if covers(f, f_sig, K, k_sig, rng, budget_s)), None)
        # a strict hit is a twist hit too; only search when the strict test missed
        twist = hit or next((h for h, f, f_sig in label_first
                             if covers_mod_twist(f, f_sig, K, k_sig, rng, budget_s=budget_s)),
                            None)
        table[K.cid] = {"name": K.name, "covered_by": hit["id"] if hit else None,
                        "family": hit.get("family") if hit else None,
                        "twist_by": twist["id"] if twist else None,
                        "twist_family": twist.get("family") if twist else None}
    return {"n_hypotheses": len(hyps), "classes": table,
            "covered": sum(1 for v in table.values() if v["covered_by"]),
            "covered_mod_twist": sum(1 for v in table.values() if v["twist_by"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("campaign", nargs="?", help="campaign directory (round_*.json)")
    ap.add_argument("--overlaps", action="store_true", help="print catalogue containment")
    ap.add_argument("--budget", type=float, default=20.0, help="seconds per containment test")
    ap.add_argument("--d", type=int, default=2, choices=[2, 3],
                    help="local dimension whose catalogue is the answer key")
    args = ap.parse_args()
    if args.overlaps or not args.campaign:
        t = time.time()
        ov = catalogue_overlaps(args.d, args.budget)
        maximal = [c for c, p in ov.items() if not p]
        print(f"{len(maximal)} maximal entries of {len(ov)} ({time.time() - t:.0f}s)")
        if not args.campaign:
            return
    rep = coverage(Path(args.campaign), args.budget, args.d)
    print(f"{rep['n_hypotheses']} distinct integrable non-trivial d={args.d} families in the campaign")
    print(f"  {'':5s}  {'':44s} {'strict':14s} mod twist")
    for cid, v in rep["classes"].items():
        mark = v["covered_by"] or "MISSING"
        twist = v["twist_by"] or "MISSING"
        print(f"  {cid}  {v['name']:44s} {mark:14s} {twist:14s} {v['twist_family'] or ''}")
    n = len(rep["classes"])
    print(f"coverage: {rep['covered_mod_twist']}/{n} catalogued d={args.d} classes "
          f"({rep['covered']}/{n} strict)")


if __name__ == "__main__":
    main()
