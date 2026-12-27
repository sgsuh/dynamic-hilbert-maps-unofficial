# Deviations from the paper

This file records every place where the implementation differs from the paper,
resolves an ambiguity, or uses a value the paper does not report. Equation
numbers refer to [arXiv:1912.02149v1](https://arxiv.org/abs/1912.02149).

The synthetic data and the static map are implemented so far. Entries about
object motion are decisions made while planning.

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

## Static map

Parameters are in `configs/static_map.yaml`. Only `r_c` comes from the paper;
all other values are **arbitrary choices**. `min_points`, `min_std`, and the
learning rate were picked after a small comparison on four frames of the
synthetic scene with a separate noise seed.

| Topic | Paper | Here |
|---|---|---|
| Quick-Means radii | One resolution `r_c`; the cited algorithm needs an inner and an outer radius | `r_i = r_c / 2` and `r_o = r_c` |
| Smallest cluster | Not given | Single points are kept (`min_points = 1`) |
| Degenerate covariances | Not discussed, although Eq. (3) inverts them | `min_std^2 I` with `min_std = 0.1` m is added to every hinge covariance |
| Kernel support | All `M` hinges in Eq. (2) | Values beyond a Mahalanobis distance of 4 (below 3.4e-4) are set to zero |
| Classifier | SGD on Eq. (4) | Mini-batch SGD with a constant learning rate; L1 by soft thresholding |
| Bias term | None in Eq. (1) | None, so space far from all hinges has probability 0.5 |
| Decision threshold | Not given | Occupied if the probability is above 0.5; unknown space counts as free |

Quick-Means follows Algorithm 1 of Guizilini & Ramos, "Towards real-time 3D
continuous occupancy mapping using Hilbert maps", IJRR 2018.

### Expected issue with object segmentation

Algorithm 1 of the DHM paper links cluster centers closer than `r_c`. The radii
above do not guarantee that: on a densely sampled wall with `r_c = 0.25`, 14% of
neighboring centers are at least `r_c` apart (up to 0.32 m). In the synthetic
scene, returns on the vehicles are themselves up to 0.25 m apart, and each
vehicle splits into 7 pieces on average. Smaller radii reduce this, but at least
2.5 pieces remained for every ratio tested. This must be resolved when
segmentation is implemented.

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
- Time step `dt` for real data
- How free-space points are sampled along each ray (for real data as well)
- Sparse ICP norm order `p` and iteration counts
- How the cluster weight `omega` relates to the classifier weight `w`, including
  whether it initializes retraining
- Reference point of the translation `t` in Eq. (13), which has no term for the
  displacement of cluster centers caused by rotation
