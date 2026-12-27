# Deviations from the paper

This file records every place where the implementation differs from the paper,
resolves an ambiguity, or uses a value the paper does not report. Equation
numbers refer to [arXiv:1912.02149v1](https://arxiv.org/abs/1912.02149).

Only the synthetic data is implemented so far; the other entries are decisions
made while planning.

## Synthetic 2D data

The paper shows a simulated scene in Figs. 2 and 3 but reports none of its
parameters. `configs/synthetic_2d.yaml` defines a similar scene, not a copy.
Only the 180 degree field of view and the 30 m range come from the paper, which
gives them for its first real 2D dataset. All other values are **arbitrary
choices**, including the geometry, speeds, frame interval (0.1 s), beam count
(361), and range noise (2 cm).

Free points are placed along each ray every 0.5 m with a random offset per ray,
stopping 0.1 m before the measured return. Rays without a return are sampled up
to the maximum range. The paper does not describe its sampling, so this scheme
and both distances are also arbitrary choices.

## Corrected misprints

| Location | Printed form | Used here |
|---|---|---|
| Eq. (4) | The logistic loss is missing its `log` | `log(1 + exp(-y w^T Phi(x)))` |
| Eq. (14) | Misplaced transpose, `R Sigma Rt^T` | `R Sigma R^T` |

## Interpretation decisions

| Topic | Paper | Decision |
|---|---|---|
| Kalman observation model, Eq. (12) | `H = [0 I]`, so the filter observes velocity | Default follows the paper. Observing position (`H = [I 0]`) will be an optional, non-paper variant for comparison. |
| Noise and weight decay, Eqs. (9), (15) | `Q = R = r_c I`; weights are multiplied by `rho` each step | Implement literally first and record the results. Alternatives will be separate options, never a silent change of the default. |

### Expected issue with the literal noise and decay

A preliminary calculation used one object moving at 1 m/step, four motion
observations (five frames), `r_c = 0.25`, `dt = 1`, and a wall-like cluster
(uniform over 0.25 m, 2 cm noise). With `Q = R = 0.25 I`, the first prediction
step gives `rho` of about 5e-7 with the paper's velocity observation and 2e-6
with position observation. Occupied weights would therefore practically vanish
after one step, which seems hard to reconcile with the F-measure of 0.826
reported at `t* = 1`. This has not yet been tested in the full pipeline.

## Open: not specified by the paper

These will be exposed as configuration parameters. Any default will be an
arbitrary choice and labelled as such.

- Association threshold `d_c` and minimum clusters per object `n_c`
- Regularization weights `lambda_1` and `lambda_2`, learning rate, SGD iterations
- Time step `dt` and number of hinges `M`
- How free-space points are sampled along each ray (for real data as well)
- Sparse ICP norm order `p` and iteration counts
- How the cluster weight `omega` relates to the classifier weight `w`, including
  whether it initializes retraining
- Reference point of the translation `t` in Eq. (13), which has no term for the
  displacement of cluster centers caused by rotation
