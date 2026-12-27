# Deviations from the paper

This file records every place where the implementation differs from the paper,
resolves an ambiguity, or uses a value the paper does not report. Equation
numbers refer to [arXiv:1912.02149v1](https://arxiv.org/abs/1912.02149).

The synthetic data, the static map, and motion estimation between two frames are
implemented so far. Entries about the Kalman filter, uncertainty propagation, and
the accumulated map are decisions made while planning.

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

## Object segmentation, association, and registration

Parameters are in `configs/motion.yaml`. The link distance `r_c` and the residual
norm (`p = 1`) follow the paper; the other values are **arbitrary choices**.

| Topic | Paper | Here |
|---|---|---|
| Link distance | Centers closer than `r_c` belong to one object (Algorithm 1) | Same by default; `link_distance_ratio` scales it (see below) |
| Shared matches | Eq. (5) allows several objects to match the same one | Allowed as well; nothing is merged at this stage |
| Pairing direction | Eqs. (6) and (7) sum over target clusters | Every target cluster is paired with its closest source cluster |
| Sparse ICP solver | Refers to Bouaziz et al. (SGP 2013) | ADMM derived from the objective. That paper could not be retrieved, so details such as the penalty may differ from it. |
| ICP starting point | Not given | The centroids are aligned first; `identity` is an option |
| Translation `t` | Origin not specified | Object motion is reported as the displacement of the source centroid, which does not depend on the world origin |

### Link distance

With `r_c = 0.25`, linking at `r_c` splits the synthetic vehicles into several
segments, because their returns are already up to 0.25 m apart and Quick-Means
does not guarantee closer centers. Motion estimates are then unusable. Linking
at `2 r_c` keeps vehicles whole ([results](results.md)). The default stays at
`r_c`; experiments that use another value must say so.

### ICP starting point

Vehicles move 0.45 m per frame, more than the distance between clusters. From
the identity, points on a long edge pair with the wrong neighbors and ICP stops
early. Aligning the centroids first reduces this, but is biased when the visible
part of an object changes. Starting from the true motion gives a mean error of
0.03 m, so a prediction from the motion model may be a better starting point.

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

- Time step `dt` for real data
- How free-space points are sampled along each ray (for real data as well)
- How the cluster weight `omega` relates to the classifier weight `w`, including
  whether it initializes retraining
- Reference point of the translation `t` in Eq. (13), which has no term for the
  displacement of cluster centers caused by rotation
