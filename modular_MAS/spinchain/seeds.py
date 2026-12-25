"""
Round-0 seeds for the spin-chain campaigns.

NOTHING HERE IS AN ANSWER. Each seed shows one idiom of the DSL and fails in a
distinct, instructive way, so the pool has something to push off:

FRONTIER (d = 3)
  * su3_exchange       h = P. Integrable and non-trivial, but a known isolated
    point (Uimin-Lai-Sutherland): it misses `family` (no parameters) and
    `novel`. The anchor every proposal is implicitly compared with.
  * blbq_line          h = S.S + b (S.S)^2, claimed as a family. Integrable only
    at isolated b (Babujian-Takhtajan, ULS, Temperley-Lieb), so the family
    claim fails at random b -- the "a sweep is not a family" lesson.
  * pair_hopping_ansatz  solve=true over a U(1) 19-vertex ansatz with pair
    hopping |02> <-> |11>, which breaks the U(1)^2 torus (the classified
    15-vertex sector). Demonstrates ansatz mode: the evaluator, not the
    proposer, finds where in the ansatz the chain is integrable.
  * general_d_exchange   dim="any", h = P + a K. Integrable for general d only
    at special a; shows the d-generic atoms and the held-out d = 4 check.

BENCHMARK (d = 2)
  * xxx_point          h = P (XXX), the textbook anchor.
  * xyz_in_field       XYZ plus a longitudinal field: proved NON-integrable
    (Shiraishi, 1803.02637), a family claim that must fail.
  * six_vertex_ansatz  solve=true over the U(1)-conserving 6-vertex ansatz.

The catalogue (catalogue.py) is never imported here, so no seed can be a
catalogued class by construction other than the two textbook anchors above.
"""

from __future__ import annotations

REFERENCE_FAMILIES: tuple[str, ...] = ()


def frontier_seeds() -> list[dict]:
    return [
        {"family": "su3_exchange",
         "spec": {"dim": "3", "h": "P", "constraints": {}, "solve": False},
         "rationale": ("The SU(3)-invariant exchange: integrable, but one isolated "
                       "known point with no parameters. The baseline to leave behind.")},
        {"family": "blbq_line",
         "spec": {"dim": "3", "h": "SS + b*SS**2", "constraints": {}, "solve": False},
         "rationale": ("Bilinear-biquadratic spin-1 claimed integrable along the whole "
                       "line in b. It is integrable only at isolated points, so the "
                       "family claim fails; shows what an unsupported sweep scores.")},
        {"family": "pair_hopping_ansatz",
         "spec": {"dim": "3",
                  "h": ("Xlt + Xgt + a*Deq + b*E(1,1,1,1) + c*(E(0,2,1,1) + E(1,1,0,2) "
                        "+ E(2,0,1,1) + E(1,1,2,0))"),
                  "constraints": {}, "solve": True},
         "rationale": ("Ansatz mode: U(1) charge conservation with pair hopping "
                       "|02> <-> |11>, which breaks the U(1)^2 torus. The evaluator "
                       "solves for the integrable locus instead of the proposer guessing it.")},
        {"family": "general_d_exchange",
         "spec": {"dim": "any", "h": "P + a*K", "constraints": {}, "solve": False},
         "rationale": ("A general-d family in the d-generic atoms: exchange plus "
                       "Temperley-Lieb. Integrable only at special a, so the family "
                       "claim fails; demonstrates dim='any'.")},
    ]


def benchmark_seeds() -> list[dict]:
    return [
        {"family": "xxx_point",
         "spec": {"dim": "2", "h": "P", "constraints": {}, "solve": False},
         "rationale": "The isotropic Heisenberg chain: the textbook integrable point."},
        {"family": "xyz_in_field",
         "spec": {"dim": "2", "h": "Sx1*Sx2 + a*Sy1*Sy2 + b*Sz1*Sz2 + c*(Sz1 + Sz2)",
                  "constraints": {}, "solve": False},
         "rationale": ("XYZ in a longitudinal field claimed as a 3-parameter family. "
                       "Proved non-integrable; shows a failing family claim.")},
        {"family": "six_vertex_ansatz",
         "spec": {"dim": "2",
                  "h": "a*E(0,0,0,0) + b*E(0,1,0,1) + c*E(0,1,1,0) + e*E(1,0,0,1) + f*E(1,0,1,0)",
                  "constraints": {}, "solve": True},
         "rationale": "Ansatz mode over the U(1)-conserving 6-vertex densities."},
    ]
