# `headon`: closed-form metric of a head-on black-hole binary

Two non-spinning black holes of total mass $M = 1$ are released from rest at a separation
of $12M$ and fall towards each other along the $z$ axis. The task is to write their
spacetime metric, in harmonic coordinates and in the centre-of-mass frame, as a **single
closed-form expression**. No exact solution is known.

```bash
python -m modular_MAS.run --problem headon --backend <backend> --model <model>
```

## Ground truth

* **Two bodies.** The post-Newtonian (PN) metric up to 2PN order (Blanchet, Faye & Ponsot
  1998, eq. 7.2), conservative part only.
* **One body.** For $m_2 = 0$ the metric is known exactly: the harmonic Schwarzschild
  solution, Lorentz-boosted along the motion.
* **Field equations.** In harmonic coordinates
  $\partial_\nu(\sqrt{-g}\,g^{\mu\nu}) = 0$, which can be checked on the proposed metric
  alone.

The one-body sector is the *anchor*: reproducing it is recall. The *frontier* is the
two-body interaction, i.e. the terms in $G^2 m_1 m_2$ and $G^3 m_1^2 m_2$, and whatever the
closed form predicts beyond 2PN.

## Hypothesis

The agent writes the contribution of body 1 and the evaluator adds its
$1 \leftrightarrow 2$ image:

```text
g_00 = -1   + [g00]                              + (1 <-> 2)
g_0i =        sum_V [V_*] V^i                    + (1 <-> 2)
g_ij = d_ij + [giso] d_ij + sum_T [T_*] T^(ij)   + (1 <-> 2)
```

There are 20 channels. Each is an expression in 24 scalars: `G`, `c`, the masses, the
distances `r1`, `r2`, `r12`, their sum `S`, and the dot products of unit vectors and
velocities. `sqrt`, `exp` and `log` are allowed, with at most 400 nodes per channel and 2500
in total. Since `c` is a symbol, a hypothesis can be exact in $v/c$ or in $G$ rather than a
table of PN coefficients.

## Evaluation

The metric is expanded in $\varepsilon = 1/c$ on a circle in the complex plane, and each
coefficient is compared with the reference at 2 mass ratios, 3 separations and 6 field
points. There are 14 gates:

| gates | what they check | tolerance |
|---|---|---|
| `newtonian` | $g_{00}$ at $\varepsilon^2$ | 1e-8 |
| `one_body_1pn`, `one_body_2pn` | one-body coefficients | 1e-6 |
| `one_body_3pn`, `one_body_4pn` | one-body coefficients beyond the two-body reference | 1e-6 |
| `pn1_g00`, `pn1_g0i`, `pn1_gij` | two-body coefficients at 1PN | 1e-6 |
| `pn2_g00`, `pn2_g0i`, `pn2_gij` | two-body coefficients at 2PN | 1e-6 |
| `generalises` | same coefficients at configurations absent from the prompts | ratio < 10 |
| `gauge_one_body` | harmonic condition, one body | 1e-6 |
| `gauge_frontier` | harmonic condition, two bodies, at the first orders where the 2PN reference violates it, relative to that violation | < 0.8 |

The last three gates, together with the 3PN and 4PN ones, exist because typing the known PN
series in as a polynomial in $1/c$ would otherwise pass. `generalises` and
`gauge_frontier` are withheld (`null`) until the gates that make them meaningful are
closed.

The score is lexicographic in the PN order:

$$\text{score} = 10\,n_{\rm open} + \min(\text{residual of the open order}, 4) + \min(\text{extra}, 4)$$

An order closes only when its one-body and two-body gates all hold, so the interaction
cannot be skipped. `extra` charges the held-out orders, poor generalisation,
`gauge_frontier` and the length of the expression.

Reference values, from the self-test:

| hypothesis | gates | score | `gauge_frontier` |
|---|---|---|---|
| exact one-body metric truncated at $\varepsilon^6$ | 5/14 | 21.48 | withheld |
| exact one-body metric | 8/14 | 20.64 | 4.75 |
| exact one-body metric + known 1PN and 2PN interaction terms | 12/14 | 10.69 | 3.24 |

## Seeds

| seed | content |
|---|---|
| `linear_superposition` | two linearised static fields |
| `static_harmonic_pair` | two exact static fields: the nonlinearity without the motion |
| `boosted_linear` | two boosted linearised fields: the motion without the nonlinearity |
| `interaction_demo` | shows how interaction terms are written, with wrong ones |

## Files

| file | role |
|---|---|
| `reference.py` | 2PN metric, kinematics, exact one-body metric, harmonic condition |
| `ansatz.py` | hypothesis language, coefficient extraction, gates and score |
| `problem.py` | the plugin: prompts, schemas and views |
| `seeds.py` | starting hypotheses |
| `corpus/papers.txt` | arXiv ids of the literature corpus |

Self-tests: `python -m modular_MAS.headon.{reference,ansatz,seeds}`.

## Limitations

* The interaction part of $g_{00}$ at $\varepsilon^6$ is checked only through its behaviour
  at large distance. A result that hinges on `pn2_g00` needs a check against eq. (7.2).
* No known hypothesis passes `gauge_frontier`. Terms at orders that no coefficient gate
  grades can lower it without being correct physics.
* Residuals are distances, not partial credit: adding a correct term can raise one while
  other terms are still missing.

## Reference

L. Blanchet, G. Faye, B. Ponsot, *Gravitational field and equations of motion of compact
binaries to 5/2 post-Newtonian order*, Phys. Rev. D **58**, 124002 (1998),
[gr-qc/9804079](https://arxiv.org/abs/gr-qc/9804079).
