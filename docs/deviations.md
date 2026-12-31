# Deviations from the paper

This file records every place where the implementation differs from the paper,
resolves an ambiguity, or uses a value the paper does not report. Equation
numbers refer to [arXiv:1912.02149v1](https://arxiv.org/abs/1912.02149).

The whole method is implemented for planar motion. So far it has only been run on
synthetic 2D data.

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

## KITTI data

The paper compensates ego-motion with GPS/IMU data and shows a sensor range of
40 m. It names neither the sequences nor any other preprocessing. Parameters are in
`configs/kitti.yaml`; all except the range are **arbitrary choices**. The
evaluation protocol is described in [results.md](results.md).

| Topic | Here |
|---|---|
| World frame | The LiDAR frame of the first scan |
| Motion during a sweep | Not corrected |
| Ground | Removed, which the paper does not mention: a plane is fitted by RANSAC, and returns less than 0.3 m above it are dropped. They would otherwise link nearby objects. One plane per scan does not fit uneven ground. |
| Recording vehicle | Returns closer than 2.5 m are dropped |
| Free space | Sampled every 1 m along 5000 random rays per scan, including rays that end on the ground or beyond 40 m |
| Directions without a return | Not in the files, so no free space is sampled there |
| Scoring area | The paper marks dynamic areas by hand and does not publish them. Here: labelled boxes of objects with a net speed of at least 0.5 m/s, plus 1 m, over all frames from `t* = 0` to 10 |
| Test data | 20 % of the rays of every scan are kept out of training and only they are scored; the paper does not say how it separates the two |
| Training history | Five scans, which the paper states for its 2D experiments only |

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
| Classifier | SGD on Eq. (4) | Mini-batch SGD with a constant learning rate, capped at an estimate of the stability limit; L1 by soft thresholding |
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
| Kalman observation model, Eq. (12) | `H = [0 I]`, so the filter observes velocity | Default follows the paper. Observing position (`H = [I 0]`) is an optional, non-paper variant for comparison; its measurement is the last position plus the ICP motion. |
| Observed velocity, `z` | ICP translation and rotation, without mentioning units | Divided by `dt` |
| Motion applied to clusters, Eqs. (13), (14) | `(R, t)` of the ICP; not stated for unobserved objects | Reobserved objects use the ICP motion, others the motion predicted by the filter |
| Rotation of cluster centers, Eq. (13) | Centers are only translated | Same by default, with `t` taken at the object centroid; `rotate_centers` also turns them |
| `Sigma + P` | `P` is 6x6 | The positional 2x2 block is used; in 3D the vertical axis gets no uncertainty |
| Initial orientation | Largest eigenvector of the object covariance | Same; its sign is arbitrary, so the angle is kept in (-pi/2, pi/2] |
| Initial velocity | New models are "initialized to identity states"; no value is given for the velocity | At rest. `initial_velocity` in `configs/motion.yaml` offers another start (see below) |
| Noise and weight decay, Eqs. (9), (15) | `Q = R = r_c I`; weights are multiplied by `rho` each step | Implemented literally, with the problem described below. Alternatives will be separate options, never a silent change of the default. |

### Observed issue with the literal noise and decay

With `Q = R = r_c I`, the weights practically vanish. In the synthetic scene the
location uncertainty of a vehicle tracked over five frames is already about 1 m,
while a cluster is about 0.1 m wide. The decay factor is then about 2e-4 per step
and, multiplied over the four tracking steps, leaves 2e-13 of the initial weight
before any prediction. The clusters are also blurred by the same 1 m. Both seem
hard to reconcile with the sharp maps and F-measures reported in the paper.

Two causes add up, and neither depends on the unit of `dt`:

- `P` grows by at least `Q` per step, because velocity observations never correct
  the position.
- `rho` compares the full `P`, not its increase, with the cluster at every step,
  so the same uncertainty is charged repeatedly.

Retraining on each new frame restores the weights in observed areas, so the
current map (`t* = 0`) is good, but predictions fail from the first step on.
Numbers are in [results.md](results.md). Two options that are **not in the
paper** reduce the problem. Neither is a default:

- `weight_decay: incremental` in `configs/dhm.yaml` multiplies the weights by
  the ratio of the new `rho` to the previous one, so each increase of `P` counts
  once.
- `process_noise` and `observation_noise` in `configs/motion.yaml` replace `r_c`.

### Start of the filter at rest

An object that starts at rest reaches only 50 %, 80 %, 92.3 %, and 97.1 % of its true
velocity after 1 to 4 exact measurements, also with the noise of the paper. A track that is
lost and started again begins at rest once more.

`initial_velocity: measured`, which is **not in the paper** and off by default, puts the first
measured velocity into the state before the step that uses it. Objects without a measurement
stay at rest. `P` is the same as for `rest`, so spreading and weight decay do not change. This
understates the uncertainty of a velocity that rests on a single measurement, and passes the
errors of that measurement on in full.

## Accumulated map

| Topic | Paper | Here |
|---|---|---|
| Classifier weights and `omega` | Relation not stated | The same quantity: decay acts on the classifier weights |
| Start of retraining | Not given | The propagated weights (`warm_start`), **arbitrary choice**; new hinges start at zero as in the IJRR 2018 paper |
| Hinge density check | Nearest neighbor in `H_a`, without distinguishing free and occupied | Same by default; `density_check: same_class` compares each class separately |
| Occupied clusters discarded by `n_c` | Only said to be ignored as objects | Not added to `H_a` either |
| Several objects matching one | Not discussed | The closest one passes on its motion model; the others are only predicted from then on |
| `H_p`, `H_c` | Hilbert maps | Only their clusters are used, so no classifier is trained for them |
| Removal of old hinges | Not discussed | None are removed, so the map keeps growing |
| Past queries | Mentioned as possible | Not implemented |

### Observed issue with free space

Free-space hinges never move or decay. They suppress any object predicted to
enter space that was observed as free, whatever the quality of its motion model.
The paper does not discuss this. Two options in `configs/dhm.yaml`, which are **not
in the paper** and off by default, weaken free space in future predictions only.
They never change the accumulated map:

- `free_half_life` halves the weights of free-space hinges every given number of
  steps, since old observations of free space become less reliable.
- `free_yields` multiplies the weight of a free-space hinge by one minus the
  increase of the largest object kernel at its center, compared with `t* = 0`.
  Only arriving objects have an effect, not those that stay in place.

### Observed issue with static structure

Every object has a motion model, including walls, as in the paper. Changes in the
visible part of a wall can look like motion, which displaces the wall in
predictions ([results](results.md)). The options below address this.

### Options for segmentation and static structure

Three options in `configs/motion.yaml` are **not in the paper** and off by default:

- `matching: grouped` matches objects both from the earlier to the later frame and
  back, and joins everything connected by a match. The parts of an object that
  splits differently in the two frames are then aligned together, and each part in
  the new frame continues the motion model of its closest predecessor.
- `moving_share` sets the motion of an object to zero unless at least this share of
  its clusters lies in newly free or newly occupied space. A cluster counts if
  another frame has a free cluster within `r_c` of it, but no occupied one. Places
  that were hidden count neither way, so a changing shadow on a wall is no evidence
  of motion. The comparison covers the last `moving_history` frames, because slow
  objects move by less than `r_c` per frame. Used alone, it takes an object without
  free space observed around it to be at rest, which is wrong for distant objects
  ([analysis](results.md#why-the-stationary-test-holds-the-van)).
- `resting_share` refines `moving_share`: an object is only held at rest if, in every
  compared frame, at least this share of its places was also occupied. The larger
  share of two directions counts: old places that are occupied now, and new places
  that were occupied then. If there is evidence for neither rest nor motion, the
  measured motion is used as if there were no test.

The values used in the results, 0.05 for `moving_share`, 0.8 for `resting_share`, and
4 frames, are **arbitrary choices**. `moving_share` was picked among 0.02, 0.05, and
0.1, and `resting_share` among 0.5, 0.7, 0.8, 0.9, and 0.95, on synthetic scenes.
