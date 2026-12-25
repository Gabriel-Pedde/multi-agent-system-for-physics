# `turb`: algebraic Reynolds-stress closure for channel flow

The Reynolds-averaged Navier-Stokes equations contain an unknown, the Reynolds stress
$\langle u_i u_j\rangle$. The task is to find a **constitutive relation** that expresses it
in terms of the mean flow, and that agrees with direct numerical simulations (DNS) of
turbulent channel flow.

```bash
python -m modular_MAS.run --problem turb --backend <backend> --model <model>
```

## Hypothesis

The quantity to predict is the anisotropy tensor
$b_{ij} = \langle u_i u_j\rangle/(2k) - \delta_{ij}/3$. If it depends only on the local
strain rate $s$ and rotation rate $w$ (normalised by $k/\varepsilon$), it can be written on
a finite basis of ten known tensors (Pope 1975). In a channel only three of them are
independent, and a hypothesis is their three coefficients:

| channel | tensor | effect |
|---|---|---|
| `g1` | $s$ | shear stress; the linear eddy-viscosity model is `g1 = -C_mu` |
| `g2` | $sw - ws$ | streamwise against wall-normal stress |
| `g3` | $s^2 - \tfrac13\mathrm{tr}(s^2)I$ | spanwise stress against the other two |

Each is an expression in two variables: `sig` $= (k/\varepsilon)\,dU/dy$ and `ret`
$= k^2/(\nu\varepsilon)$. `Abs`, `exp`, `log`, `sqrt` and `tanh` are allowed, with at most
24 nodes per channel and 48 in total. The wall distance is not available: a closure that
reads the geometry is a fit of this one flow.

## Ground truth

The DNS of Lee & Moser (2015), included in `data/`. The cases $Re_\tau = 550$, 1000 and 2000
are graded. $Re_\tau = 5200$ is held out: it is evaluated and saved, but never scored nor
shown to the agents. $Re_\tau = 180$ is used only by the self-tests.

In the log layer, the data show that the effective $C_\mu$ falls from 0.073 to 0.045 with
the Reynolds number, so `ret` is needed, and that the normal stresses are far from the zero
anisotropy of a linear model.

## Evaluation

* **A priori:** the closure receives the DNS values of `sig` and `ret` and its anisotropy is
  compared with the measured one.
* **A posteriori:** the closure is put back into the mean momentum equation, with $k$ and
  $\varepsilon$ from the DNS, and the resulting velocity profile is compared with the DNS.

| gate | quantity | tolerance |
|---|---|---|
| `shear_log` | RMS error of $b_{12}$, log layer | 0.035 |
| `shear_all` | RMS error of $b_{12}$, all stations | 0.045 |
| `normal_log` | RMS error of $b_{11}, b_{22}$, log layer | 0.030 |
| `normal_buffer` | RMS error of $b_{11}, b_{22}$, $5 \le y^+ \le 30$ | 0.045 |
| `loglaw` | RMS error of $U^+$, $y^+ \ge 30$ | 2.80 |
| `isotropy` | $\max \lvert b\rvert$ without shear | 1e-3 |
| `realizable_offdata` | physically possible stress on a box beyond the data | eigenvalues $\ge 0$ |
| `parsimony` | total nodes | $\le 48$ |

The score is

$$\text{score} = n_{\rm missed} + \frac{r}{1+r}, \qquad
r = \mathrm{mean}\left[\log_2(1 + x_i)\right],$$

where the $x_i$ are the five data residuals divided by their tolerances and the node count
divided by 48. Its integer part is the number of missed gates. `--tol X` multiplies the
tolerances by `X`.

A **discovery** must pass every gate and also the five data gates at $Re_\tau = 5200$.
`channel.SOLVABILITY_WITNESS` passes the eight gates (score 0.46) but not the held-out
case, where its `loglaw` error is 6.49 against 2.62 on the graded cases. It proves that the
gates can be satisfied and is never shown to the agents.

## Seeds

| seed | expression |
|---|---|
| `constant_cmu` | `g1 = -0.1` |
| `shear_limited` | `g1 = -0.12/(1 + 0.02*sig**2)` |
| `normal_demo` | `g1 = -0.1`, `g2 = 0.01`, `g3 = -0.01` (wrong signs on purpose) |

None depends on `ret`.

## Files

| file | role |
|---|---|
| `dns.py` | loads the DNS and defines stations and layers |
| `closure.py` | hypothesis language and tensor basis |
| `channel.py` | the two measurements, gates and score |
| `problem.py` | the plugin: prompts, schemas and views |
| `seeds.py` | starting hypotheses |
| `data/` | DNS profiles |
| `corpus/papers.txt` | arXiv ids of the literature corpus |

Self-tests: `python -m modular_MAS.turb.{dns,closure,channel}`.

## Limitations

* The velocity profile depends only on `g1`: passing `loglaw` says nothing about the normal
  stresses.
* At any single station some `(g1, g2, g3)` matches the DNS exactly, so a-priori agreement
  alone proves little. The held-out case is the real test.
* No local algebraic closure can reproduce the normal stresses for $y^+ < 5$, so they are
  not graded there.
* The best `loglaw` error found for a closure in these two variables is about 2.3, hence the
  loose tolerance.

## References

* S. B. Pope, *A more general effective-viscosity hypothesis*, J. Fluid Mech. **72**,
  331-340 (1975).
* M. Lee, R. D. Moser, *Direct numerical simulation of turbulent channel flow up to
  $Re_\tau \approx 5200$*, J. Fluid Mech. **774**, 395-415 (2015). Data:
  <https://turbulence.oden.utexas.edu/channel2015/>. Cite this paper when using the files in
  `data/`.
