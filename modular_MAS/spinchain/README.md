# `spinchain`: integrable nearest-neighbour spin chains

The task is to find two-site Hamiltonian densities $h$ on
$\mathbb C^d\otimes\mathbb C^d$ whose chain $H = \sum_n h_{n,n+1}$ is **integrable**. A
hypothesis is a symbolic family $h(\text{params}; d)$, claimed to be integrable for every
value of its parameters.

| `--problem` | local dimension | goal |
|---|---|---|
| `spinchain` | $d = 3$, or any $d$ | an integrable family not equivalent to any known model |
| `spinchain_bench` | $d = 2$, completely classified | rediscover as many of the 20 catalogued classes as possible |

```bash
python -m modular_MAS.run --problem spinchain       --backend <backend> --model <model>
python -m modular_MAS.run --problem spinchain_bench --backend <backend> --model <model>
python -m modular_MAS.spinchain.coverage output/spinchain_benchmark/campaign_<stamp>  # benchmark result
```

## Hypothesis

```text
dim          "2" | "3" | "any"
h            operator expression (* is the matrix product), built from
             atoms: Id P K Pg Deq Dlt Dgt Xlt Xgt SS Sx1..Sm2 Z1 Z2 X1 X2 J1 J2
             and, at fixed d, matrix units E(i,j,k,l) e1(a,b) e2(a,b)
             any other name is a free parameter (at most 6)
constraints  relations between parameters, e.g. {"c": "a*b"}
solve        true = ansatz mode
```

For example, `P + a*K` or `Xlt + Xgt + cosh(eta)*Deq + sinh(eta)*(Dlt - Dgt)`.

In **ansatz mode** the agent proposes only a structure with unknown coefficients. The
evaluator searches for the values that make it integrable, fits the relations between
them, and verifies the resulting family at new random points.

## Evaluation

**Integrability.** For an integrable chain the next conserved charge is
$Q_3 = \sum_n [h_{n,n+1}, h_{n+1,n+2}] + \sum_n g_{n,n+1}$ for some two-site operator $g$. The
evaluator solves for the best $g$ and measures how far $[Q_2, Q_3]$ (with $Q_2 = H$) is
from zero on a short periodic chain. Integrable models give about 1e-16.

**Novelty.** A numerical matcher decides whether $h$ equals a catalogued model up to a
change of local basis, scale, shift, telescoping terms, transposition and reflection. The
catalogue has 20 entries at $d = 2$ and 16 at $d = 3$. The agents see only opaque
identifiers of the classes they land on.

| gate | condition |
|---|---|
| `integrable` | residual < 1e-8 at 3 random parameter points |
| `nontrivial` | $h$ is not a commuting density, which passes the test vacuously |
| `family` | at least one parameter survives the equivalences above |
| `parsimony` | at most 90 nodes |
| `novel` (`spinchain` only) | no catalogue match, and outside the classified $U(1)^2$ sector |

The score is the number of missed gates plus a fraction in $[0, 1)$ built from the residual,
the number of independent parameters, the size and, for `spinchain`, the novelty. Families
with `dim = "any"` are also evaluated at $d = 4$, which is held out: it is part of the
discovery bar but is never scored or shown to the agents.

**Benchmark metric.** `coverage.py` counts the catalogued classes a campaign has found. A
class counts only if a family contains a generic member of it, not just a special point.

## Literature ablation

`configs/` holds three configurations of `spinchain_bench` that differ only in the
literature:

| file | literature |
|---|---|
| `bench_A_nolit.md` | none |
| `bench_B_methods.md` | `corpus_methods/`: the corpus without the 11 papers that state $d = 2$ classes (listed in `HELD_OUT.json`) |
| `bench_C_full.md` | the full `corpus/` |

```bash
python -m modular_MAS.run --config modular_MAS/spinchain/configs/bench_A_nolit.md --backend vllm --model <model>
```

Download the papers of `corpus/` and `corpus_methods/` first, as described in the
[main README](../../README.md#literature-corpus).

## Seeds

| problem | seeds |
|---|---|
| `spinchain` | `su3_exchange`, `blbq_line`, `pair_hopping_ansatz`, `general_d_exchange` |
| `spinchain_bench` | `xxx_point`, `xyz_in_field`, `six_vertex_ansatz` |

## Files

| file | role |
|---|---|
| `operators.py` | hypothesis language |
| `integrability.py` | integrability test, non-triviality, independent parameters |
| `gauge.py` | equivalence matcher |
| `catalogue.py` | known models |
| `solver.py` | ansatz mode |
| `evaluate.py` | gates, score and fingerprint |
| `coverage.py` | benchmark coverage |
| `problem.py`, `seeds.py` | the plugin and its starting hypotheses |

Self-tests: `python -m modular_MAS.spinchain.{operators,integrability,catalogue,gauge,solver}`.

## Limitations

* The integrability condition is necessary. All known classifications suggest that it is
  also sufficient, but a claim needs the $R$-matrix.
* The $d = 3$ catalogue is partial. Among the missing models are Izergin-Korepin,
  $osp(1|2)$ and several 19-vertex models: a hypothesis equivalent to one of them would be
  reported as novel.
* "No match" means that none was found within the time budget, not a proof of
  inequivalence.
* An evaluation takes about 0.1 s for a non-integrable family and 10-60 s for an integrable
  one, plus up to 60 s in ansatz mode.

## References

* M. de Leeuw, A. Pribytok, P. Ryan, *Classifying integrable spin-1/2 chains with nearest
  neighbour interactions*, [arXiv:1904.12005](https://arxiv.org/abs/1904.12005).
* L. Corcoran, M. de Leeuw, *All regular 4×4 solutions of the Yang-Baxter equation*,
  [arXiv:2306.10423](https://arxiv.org/abs/2306.10423).
* M. de Leeuw, C. Paletta, A. Pribytok, A. L. Retore, P. Ryan, *Yang-Baxter and the Boost:
  splitting the difference*, [arXiv:2010.11231](https://arxiv.org/abs/2010.11231).
* A. Klümper, S. I. Matveenko, J. Zittartz, *Exact solution of new integrable
  nineteen-vertex models and quantum spin-1 chains*,
  [cond-mat/9409116](https://arxiv.org/abs/cond-mat/9409116).
* M. P. Grabowski, P. Mathieu, *Integrability test for spin chains*,
  [hep-th/9412039](https://arxiv.org/abs/hep-th/9412039).
