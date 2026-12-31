# Results

## Static map on synthetic data

Command: `python scripts/evaluate_static.py` (100 trials per row). Each trial
uses a random frame and noise seed, trains on 80% of the beams, and tests on the
returns and free samples of the other 20%.

| `r_c` (m) | Clusters | AUC | NLL | Accuracy | F-measure | Update time (ms) |
|---|---|---|---|---|---|---|
| 0.05 | 10020 | 0.991 | 0.378 | 0.995 | 0.892 | 351 |
| 0.1 | 9494 | 0.990 | 0.324 | 0.996 | 0.896 | 337 |
| 0.25 | 7257 | 0.993 | 0.238 | 0.996 | 0.913 | 294 |
| 0.5 | 3910 | 0.998 | 0.087 | 0.997 | 0.935 | 226 |
| 1 | 1404 | 0.999 | 0.026 | 0.998 | 0.940 | 167 |
| 2 | 425 | 0.999 | 0.016 | 0.997 | 0.922 | 128 |
| 5 | 90 | 0.996 | 0.023 | 0.993 | 0.800 | 106 |
| 10 | 31 | 0.973 | 0.046 | 0.985 | 0.458 | 104 |

The values are **not comparable** with Table II of the paper, which uses real
scans and does not describe its test points. Update time covers clustering,
features, and training in single-threaded Python, measured with 8 trials
running in parallel.

Comparison of trends:

- **Same:** the number of clusters and the update time fall as `r_c` grows, and
  quality drops clearly at 5 m and above.
- **Different:** the paper finds the best NLL and F-measure at `r_c = 0.25`.
  Here the best F-measure is at 1 m and the best NLL at 2 m. Likely reasons are
  the simple scene of straight edges, and free samples 0.5 m apart, which leave
  small gaps of unknown space between hinges when `r_c` is small.
- **Different:** there are far more clusters at small `r_c` (7257 against 645 at
  0.25 m), which suggests that the paper used much sparser free-space points.

## Motion between two frames on synthetic data

Command: `python scripts/evaluate_motion.py`, with and without
`--initialization identity` (10 noise seeds, all 43 frame pairs, `r_c = 0.25` m).
Both vehicles move 0.450 m per frame. Errors are distances between the estimated
and true displacement of matched vehicle segments, weighted by cluster count.

| Link distance | Segments per vehicle | Vehicle clusters dropped | Mean / median error, centroid start (m) | Mean / median error, identity start (m) |
|---|---|---|---|---|
| `r_c` (paper) | 3.26 | 20.0% | 0.520 / 0.436 | 0.458 / 0.445 |
| `1.5 r_c` | 1.20 | 5.5% | 0.375 / 0.167 | 0.353 / 0.372 |
| `2 r_c` | 0.96 | 4.7% | 0.089 / 0.033 | 0.180 / 0.063 |
| `3 r_c` | 0.96 | 4.5% | 0.129 / 0.034 | 0.219 / 0.069 |

- At the paper's link distance, the error is about as large as the motion itself.
- No vehicle segment contained clusters of another object, and at least 98.9% of
  matched vehicle segments were matched to the same vehicle.
- Values below one segment per vehicle come from frames in which a vehicle is
  almost hidden and has fewer than `min_clusters` clusters.

## Motion prediction and weight decay on synthetic data

Command: `python scripts/evaluate_uncertainty.py --link-ratio 2`. Vehicles are
tracked over five frames and then predicted for `t*` steps without new data (540
tracks, 10 noise seeds). **The link distance is `2 r_c`, not the paper's `r_c`**,
which fragments the vehicles. Other settings are the defaults: `Q = R = 0.25 I`
and `dt = 0.1` s. Values are medians. "Weight left" is the fraction of the
initial weight after all steps since the first frame, without retraining.

| `t*` | Displacement error (m), velocity / position | Location std (m), velocity / position | `rho` of the step, velocity / position | Weight left, velocity / position |
|---|---|---|---|---|
| 0 | 0.251 / 0.251 | 1.00 / 0.40 | 2.0e-04 / 7.2e-03 | 1.8e-13 / 4.5e-09 |
| 1 | 0.365 / 0.692 | 1.12 / 0.65 | 1.3e-04 / 1.1e-03 | 2.4e-17 / 5.0e-12 |
| 3 | 0.516 / 1.574 | 1.34 / 1.01 | 6.6e-05 / 2.0e-04 | 1.4e-25 / 4.0e-19 |
| 5 | 0.645 / 2.455 | 1.54 / 1.33 | 3.7e-05 / 6.7e-05 | 2.7e-34 / 3.0e-27 |
| 8 | 0.847 / 3.777 | 1.86 / 1.79 | 1.8e-05 / 2.1e-05 | 3.1e-48 / 8.4e-41 |
| 10 | 1.000 / 4.656 | 2.10 / 2.10 | 1.1e-05 / 1.1e-05 | 4.9e-58 / 1.4e-50 |

- **Prediction:** the paper's velocity observation predicts far better than
  position observation. After 10 steps, in which a vehicle moves 4.5 m, the
  errors are 1.0 m and 4.7 m. With `dt = 1` (time counted in frames,
  `--time-step 1`) they are 1.0 m and 1.9 m.
- **Decay:** weights vanish with either observation model. This also holds for
  `dt = 1`. With `Q = R = 0.001 I`, 27% is left at `t* = 0`, but only 4.5e-6 at
  `t* = 10` (velocity observation, `dt = 0.1` s).
- The error at `t* = 0` is the drift accumulated over four ICP alignments.

## Future occupancy on synthetic data

Command: `python scripts/evaluate_prediction.py` plus the options below. As in
Table I of the paper, five frames are incorporated into an empty map, which is
then queried `t*` steps ahead without new data. HM is a static map of the fifth
frame. There are 40 runs (8 starting frames, 5 noise seeds).

**Evaluation area:** the paper annotated areas with dynamic motion by hand. Here
they are the bounding boxes of the true vehicle paths from `t* = 0` to 10, plus
1 m. Unknown space counts as free, and counts are pooled over all runs.

| F-measure at `t*` = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| HM | 0.941 | 0.811 | 0.609 | 0.419 | 0.115 | 0.011 |
| DHM, literal (link `r_c`, `Q = R = r_c I`, paper decay) | 0.920 | 0.314 | 0.201 | 0.314 | 0.056 | 0.000 |
| DHM, link `2 r_c` | 0.915 | 0.357 | 0.234 | 0.371 | 0.066 | 0.000 |
| + `--weight-decay incremental` | 0.915 | 0.794 | 0.490 | 0.288 | 0.036 | 0.000 |
| + `--noise 0.001`, paper decay | 0.954 | 0.841 | 0.379 | 0.271 | 0.072 | 0.000 |
| + `--noise 0.001 --weight-decay incremental` | 0.955 | 0.883 | 0.693 | 0.486 | 0.118 | 0.013 |
| + the same and `--density-check same_class` | 0.955 | 0.887 | 0.700 | 0.473 | 0.087 | 0.012 |
| Paper, dataset 1: HM | 0.824 | 0.707 | 0.581 | 0.418 | 0.345 | 0.139 |
| Paper, dataset 1: DHM | 0.844 | 0.826 | 0.803 | 0.756 | 0.710 | 0.663 |

The four rows starting with "+" also use the link distance `2 r_c`. The paper's
rows come from real data and are only listed to compare trends.

- **The paper's main result is not reproduced.** Followed literally, DHM predicts
  worse than the static map from `t* = 1` on.
- Small noise and incremental decay together, neither of which is in the paper,
  make DHM better than HM up to `t* = 5`, but predictions still fail at 8 and 10.

### Why long predictions still fail

A separate check on five starting frames (small noise, incremental decay,
`same_class`) replaced parts of the map at prediction time:

| F-measure / recall at `t*` = | 1 | 5 | 10 |
|---|---|---|---|
| Unchanged | 0.894 / 0.94 | 0.502 / 0.45 | 0.000 / 0.00 |
| True object velocities | 0.914 / 0.95 | 0.581 / 0.46 | 0.022 / 0.01 |
| Free-space hinges removed | 0.570 / 1.00 | 0.489 / 0.90 | 0.365 / 0.74 |
| Both | 0.577 / 1.00 | 0.514 / 0.90 | 0.445 / 0.78 |

Motion errors are therefore not the main cause. Free-space hinges have no motion
model, as in the paper. When a vehicle is predicted to enter space that was
observed as free, their negative weights cancel its positive ones. Removing them
restores recall but lowers precision, because nothing marks free space anymore.

### Weakening free space in predictions

Command: `python scripts/evaluate_prediction.py --link-ratio 2 --noise 0.001
--weight-decay incremental --half-lives 8`. **None of these options are in the
paper.** *Fade* halves free-space weights every 8 predicted steps; *yield* weakens
them where an object is predicted to arrive. The half-life was chosen among 1, 2,
4, and 8 with other noise seeds of the same scene, so it may be specific to it.

| F-measure at `t*` =, dynamic areas | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| HM | 0.941 | 0.811 | 0.609 | 0.419 | 0.115 | 0.011 |
| DHM (small noise, incremental decay) | 0.955 | 0.883 | 0.693 | 0.486 | 0.118 | 0.013 |
| + fade | 0.955 | 0.886 | 0.742 | 0.609 | 0.335 | 0.200 |
| + yield | 0.955 | 0.894 | 0.768 | 0.670 | 0.459 | 0.330 |
| + fade and yield | 0.955 | 0.891 | 0.767 | 0.688 | 0.529 | 0.445 |

- Fade and yield together raise recall at `t* = 10` from 0.009 to 0.494, and
  precision from 0.019 to 0.405.
- They only help together with the other two options. At `t* = 10` the F-measure
  is 0.000 with the paper's decay, for either noise level, and 0.133 with
  incremental decay and the paper's noise.

Scored on **all test points of the scene** (`--whole-scene`):

| F-measure at `t*` =, whole scene | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| HM | 0.948 | 0.917 | 0.854 | 0.794 | 0.700 | 0.656 |
| DHM (small noise, incremental decay) | 0.966 | 0.932 | 0.850 | 0.771 | 0.658 | 0.593 |
| + fade and yield | 0.966 | 0.925 | 0.849 | 0.791 | 0.708 | 0.666 |

Here DHM is only about as good as HM from `t* = 3` on, which means that it
predicts static structure worse. A likely cause was seen in single runs: the
visible part of a wall changes as a vehicle's shadow moves along it, ICP takes
this for motion, and walls were given speeds of 3 to 4.5 m/s.

### Update time

One update took 533 ms with the literal settings and 476 ms with link distance
`2 r_c`, small noise, and incremental decay (3 runs each, single-threaded Python,
first frame excluded). The paper reports about 70 ms in 2D with C++ on a laptop.

## KITTI loader check

Drives 0017 and 0005 of 2011_09_26, preprocessed with `configs/kitti.yaml`. This
checks the input data only; no map was built. `scripts/plot_kitti.py` shows the
same from above.

| | 0017 | 0005 |
|---|---|---|
| Scans | 114 | 154 |
| Largest distance of the sensor from its start | 0.08 m | 62.1 m |
| Ground height below the sensor, range over scans | 1.73 m | 1.71 to 1.79 m |
| Occupied points per scan, median | 24,034 | 47,490 |
| Median nearest-neighbor distance, scans 10 apart, compensated | 0.035 m | 0.164 m |
| Same without ego-motion compensation | 0.033 m | 1.103 m |
| Labels / labels that moved | 4 / 4 | 15 / 5 |
| Scans with a moving label | 59 (0 to 58) | 154 |

- 0017 has a static sensor and 0005 a moving one.
- Labels cover the front of the vehicle only. In 0017 all box centers lie within
  45 degrees of the forward direction, while other vehicles visibly move behind the
  sensor. Those are unlabelled and cannot be scored.
- Net speed separates moving from parked objects: every parked one is at or below
  0.22 m/s (pose and labelling error), every moving one at or above 1.05 m/s.
- A single plane does not follow slopes. The rising terrain on the left of 0017
  stays in the data as occupied.

## KITTI predictions

`scripts/evaluate_kitti.py`, comparable in purpose to Table III. Five scans are
incorporated, then the map is queried `t*` scans (0.1 s each) ahead. HM is trained
on the fifth scan only. Runs start every 4 scans in 0017 (12 runs) and every 8 in
0005 (18 runs), with one random seed. Only rays kept out of training are scored,
and only near labelled objects that moved ([details](deviations.md#kitti-data)).

"With options" stands for `--link-ratio 2 --noise 0.001 --weight-decay incremental
--density-check same_class`, none of which is in the paper. They were chosen on the
synthetic scene and not tuned on KITTI. Their individual effects were not measured
here.

| F-measure at t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0017, static sensor** | | | | | | |
| HM | 0.715 | 0.478 | 0.079 | 0.000 | 0.000 | 0.000 |
| DHM, literal | 0.440 | 0.048 | 0.006 | 0.000 | 0.000 | 0.000 |
| DHM, with options | 0.764 | 0.684 | 0.599 | 0.468 | 0.324 | 0.213 |
| + `free_half_life` 8 | 0.764 | 0.678 | 0.591 | 0.465 | 0.332 | 0.256 |
| + `free_yields` | 0.764 | 0.674 | 0.595 | 0.473 | 0.344 | 0.248 |
| + both | 0.764 | 0.670 | 0.586 | 0.457 | 0.335 | 0.258 |
| Paper, DHM | 0.858 | | | | | 0.649 |
| **0005, moving sensor** | | | | | | |
| HM | 0.658 | 0.445 | 0.180 | 0.128 | 0.081 | 0.071 |
| DHM, literal | 0.344 | 0.338 | 0.181 | 0.021 | 0.007 | 0.008 |
| DHM, with options | 0.710 | 0.668 | 0.564 | 0.440 | 0.294 | 0.233 |
| + `free_half_life` 8 | 0.710 | 0.661 | 0.556 | 0.431 | 0.286 | 0.219 |
| + `free_yields` | 0.710 | 0.660 | 0.560 | 0.434 | 0.291 | 0.224 |
| + both | 0.710 | 0.654 | 0.545 | 0.420 | 0.277 | 0.215 |
| Paper, DHM | 0.837 | | | | | 0.625 |

- **The results of the paper are not reproduced.** Its sequences and scoring areas
  are unknown, so the numbers are not directly comparable, but the literal settings
  fall below HM at almost every step, and even with the options the F-measure drops
  much faster than in the paper.
- With the options, DHM is better than HM at every `t*` on both drives.
- The free-space options, which help a lot in the synthetic scene, make little
  difference here.
- At `t* = 0` recall is about 0.99 and precision 0.55 to 0.62 (with options): free
  points near surfaces are often predicted as occupied.
- An update takes 7 s for the first scan and up to 31 s for the fifth with the
  options (41 s literal), measured with several runs in parallel. The paper reports
  about 0.12 s.

### Velocity errors

Velocity after five scans compared with the labels, both with `--noise 0.001`, for
the largest segment of each object (median / mean error in m/s):

| | Label speed | Link 2 r_c | Link r_c (paper) |
|---|---|---|---|
| 0017, cars (14 cases) | 10.8 | 0.46 / 2.04 | 1.83 / 3.96 |
| 0005, van (18) | 6.0 | 0.54 / 1.67 | 4.49 / 4.78 |
| 0005, cyclist (18) | 4.8 | 0.13 / 0.16 | 0.26 / 0.63 |

With a link distance of `r_c`, cars split into about 7 segments and the van into 6;
with `2 r_c` into about 2.

As a diagnosis only, the velocities of the moving objects were replaced by those of
the labels before predicting ("with options", same trained maps). This is not a
result of the method, since it uses the labels:

| F-measure at t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| 0017, label velocities | 0.764 | 0.730 | 0.727 | 0.666 | 0.578 | 0.485 |
| 0005, label velocities | 0.710 | 0.681 | 0.602 | 0.498 | 0.365 | 0.295 |

Wrong velocities therefore explain about half of the loss from `t* = 0` to 10 in
0017, but only a small part in 0005. The rest is unexplained. This diagnosis and the
velocity comparison were one-off scripts that are not in the repository.

### Causes of the decline

One-off analyses on the same drives, not in the repository. All use the settings
"with options" unless stated otherwise.

**Inconsistent segmentation.** Objects are matched by their closest clusters, so when
a car splits differently in two scans, its body can be matched to a small fragment.
In 0017 the largest segment of a car has a mean velocity error of 0.54 m/s per scan
pair if the matched segments have similar sizes (37 pairs), and 6.98 m/s if the
sizes differ by more than a factor of 1.5 (4 pairs). A larger link distance reduces
this, but merges people and cyclists with nearby structure:

| Mean velocity error (m/s) | 2 r_c | 3 r_c | 4 r_c |
|---|---|---|---|
| 0017, cars (41 pairs) | 1.17 | 1.01 | 0.63 |
| 0005, van (48) | 0.68 | 0.42 | 0.44 |
| 0005, cyclist (51) | 0.31 | 0.31 | 2.19 |

| F-measure at t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| 0017, 2 r_c | 0.764 | 0.684 | 0.599 | 0.468 | 0.324 | 0.213 |
| 0017, 3 r_c | 0.786 | 0.743 | 0.707 | 0.582 | 0.426 | 0.321 |
| 0017, 4 r_c | 0.794 | 0.764 | 0.737 | 0.624 | 0.478 | 0.375 |
| 0005, 2 r_c | 0.710 | 0.668 | 0.564 | 0.440 | 0.294 | 0.233 |
| 0005, 3 r_c | 0.711 | 0.675 | 0.571 | 0.446 | 0.300 | 0.262 |
| 0005, 4 r_c | 0.709 | 0.658 | 0.553 | 0.409 | 0.276 | 0.250 |

These rows compare settings on the evaluation data itself. Picking the best one would
be tuning on the test data, so it should not be reported as an independent result.

**Spurious motion of static structure.** In nine maps of 0005, 62 % of the objects
outside the moving labels have an estimated speed above 0.5 m/s. Some may be real but
unlabelled movers. Stopping all of them, in addition to using label velocities for
the labelled ones, shows the effect (a diagnosis that uses labels, not a result):

| F-measure at t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| 0017, label velocities | 0.764 | 0.730 | 0.727 | 0.666 | 0.578 | 0.485 |
| 0017, and all others stopped | 0.764 | 0.723 | 0.718 | 0.647 | 0.559 | 0.471 |
| 0005, label velocities | 0.710 | 0.681 | 0.602 | 0.498 | 0.365 | 0.295 |
| 0005, and all others stopped | 0.710 | 0.684 | 0.630 | 0.556 | 0.422 | 0.354 |

**Constant velocity.** Extrapolating the labels themselves at constant velocity misses
the true position after 10 scans by a median of 0.19 m for the cars in 0017, but
0.42 m for the van and 0.51 m for the cyclist in 0005, which turn or change speed.
Hinges are only about 0.1 m wide, so this probably matters, but its effect on the
F-measure was not isolated.

Even with both corrections the F-measure in 0005 halves by `t* = 10`. The rest of the
decline is unexplained; surfaces that become visible later are one possible reason.

## Options for segmentation and static structure

Synthetic scene, 3 noise seeds that were not used to choose the options (10 to 12).
KITTI results follow [below](#the-same-options-on-kitti). The options are described in
[deviations.md](deviations.md#options-for-segmentation-and-static-structure).

Velocity errors after five frames, median / mean in m/s, from
`scripts/evaluate_tracking.py --noise 0.001 --density-check same_class`:

| | Moving, link r_c | Static, link r_c | Moving, link 2 r_c | Static, link 2 r_c |
|---|---|---|---|---|
| Neither | 3.16 / 3.73 | 2.12 / 2.89 | 0.29 / 0.91 | 0.98 / 2.40 |
| `grouped` | 2.45 / 2.61 | 1.14 / 1.44 | 0.29 / 0.92 | 0.55 / 1.12 |
| `grouped`, `moving_share` 0.05 | 2.31 / 2.51 | 0.00 / 0.06 | 0.29 / 0.92 | 0.00 / 0.03 |

Slow objects need the history. Same measure at a link distance of 2 r_c for vehicles
slowed down with `--speed`, seeds 0 to 2, `closest` matching:

| Moving objects | 1 m/s | 2 m/s | 4.5 m/s |
|---|---|---|---|
| Without `moving_share` | 0.14 / 0.19 | 0.19 / 0.34 | 0.32 / 1.01 |
| 0.05, one earlier frame | 1.00 / 1.00 | 1.94 / 1.61 | 0.32 / 1.04 |
| 0.05, four earlier frames | 0.17 / 0.21 | 0.22 / 0.34 | 0.32 / 1.01 |

With a single earlier frame, slow objects are wrongly held at rest.

F-measure over the whole scene, `--link-ratio 2 --noise 0.001 --weight-decay
incremental --density-check same_class --whole-scene`:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| HM | 0.953 | 0.915 | 0.855 | 0.795 | 0.705 | 0.659 |
| DHM | 0.970 | 0.936 | 0.846 | 0.768 | 0.646 | 0.581 |
| DHM, `grouped` | 0.971 | 0.946 | 0.877 | 0.805 | 0.690 | 0.622 |
| DHM, `moving_share` 0.05 | 0.973 | 0.950 | 0.891 | 0.834 | 0.754 | 0.723 |
| DHM, both | 0.973 | 0.950 | 0.891 | 0.834 | 0.755 | 0.724 |
| DHM, both, `free_yields`, `free_half_life` 8 | 0.973 | 0.947 | 0.898 | 0.857 | 0.807 | 0.788 |

- With `moving_share`, DHM is better than HM at every `t*` over the whole scene, also
  without weakening free space.
- Near the moving vehicles, neither option changes the F-measure by more than 0.002.
- `grouped` helps moving objects only at a link distance of r_c, where they
  split often. At 2 r_c the vehicles of this scene are rarely split, so the case
  that motivated it, cars at 2 r_c in KITTI, is not tested here.

### The same options on KITTI

Same protocol as [KITTI predictions](#kitti-predictions), with the values above kept
fixed (`moving_share` 0.05, 4 earlier frames, link distance 2 r_c). "DHM" is "with
options" there. The two drives are **not independent test data**: the options were
designed after analysing the errors on them. One random seed.

F-measure near moving objects:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0017, static sensor** | | | | | | |
| HM | 0.715 | 0.478 | 0.079 | 0.000 | 0.000 | 0.000 |
| DHM | 0.764 | 0.684 | 0.599 | 0.468 | 0.324 | 0.213 |
| DHM, `grouped` | 0.787 | 0.740 | 0.684 | 0.565 | 0.398 | 0.298 |
| DHM, `moving_share` | 0.766 | 0.682 | 0.596 | 0.467 | 0.324 | 0.217 |
| DHM, both | 0.787 | 0.740 | 0.683 | 0.565 | 0.395 | 0.291 |
| Paper, DHM | 0.858 | | | | | 0.649 |
| **0005, moving sensor** | | | | | | |
| HM | 0.658 | 0.445 | 0.180 | 0.128 | 0.081 | 0.071 |
| DHM | 0.710 | 0.668 | 0.564 | 0.440 | 0.294 | 0.233 |
| DHM, `grouped` | 0.713 | 0.681 | 0.601 | 0.499 | 0.347 | 0.277 |
| DHM, `moving_share` | 0.711 | 0.665 | 0.567 | 0.465 | 0.314 | 0.257 |
| DHM, both | 0.709 | 0.674 | 0.585 | 0.481 | 0.330 | 0.272 |
| Paper, DHM | 0.837 | | | | | 0.625 |

F-measure over the whole scene (`--whole-scene`):

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0017, static sensor** | | | | | | |
| HM | 0.681 | 0.660 | 0.606 | 0.583 | 0.571 | 0.566 |
| DHM | 0.704 | 0.680 | 0.647 | 0.611 | 0.550 | 0.513 |
| DHM, `grouped` | 0.743 | 0.741 | 0.724 | 0.696 | 0.638 | 0.598 |
| DHM, `moving_share` | 0.749 | 0.743 | 0.728 | 0.707 | 0.659 | 0.627 |
| DHM, both | 0.751 | 0.751 | 0.741 | 0.722 | 0.673 | 0.640 |
| **0005, moving sensor** | | | | | | |
| HM | 0.762 | 0.752 | 0.723 | 0.700 | 0.654 | 0.621 |
| DHM | 0.794 | 0.752 | 0.698 | 0.660 | 0.611 | 0.576 |
| DHM, `grouped` | 0.809 | 0.802 | 0.776 | 0.743 | 0.692 | 0.656 |
| DHM, `moving_share` | 0.806 | 0.799 | 0.771 | 0.732 | 0.674 | 0.640 |
| DHM, both | 0.807 | 0.801 | 0.775 | 0.739 | 0.681 | 0.647 |

Velocity after five scans, from a one-off script that is not in the repository.
Errors are for the largest segment of each labelled mover (median / mean, m/s).
"Others" are the segments of the last scan outside the moving labels:

| | None | `grouped` | `moving_share` | Both |
|---|---|---|---|---|
| 0017, cars (14 cases) | 0.63 / 2.27 | 0.48 / 0.73 | 0.63 / 2.27 | 0.48 / 0.73 |
| 0005, van (18) | 0.44 / 1.52 | 0.35 / 0.69 | 0.44 / 1.85 | 0.35 / 1.10 |
| 0005, cyclist (18) | 0.17 / 0.21 | 0.17 / 0.21 | 0.17 / 0.21 | 0.17 / 0.21 |
| 0017, others above 0.5 m/s | 39 % | 35 % | 7.5 % | 8.1 % |
| 0005, others above 0.5 m/s | 44 % | 46 % | 16 % | 16 % |

- `grouped` improves the F-measure at every `t*`, on both drives and in both areas.
  It removes most of the large velocity errors of cars and the van.
- `moving_share` stops most of the spurious motion, and helps over the whole scene
  when used alone. On top of `grouped` it helps in 0017 (whole scene) but lowers every
  score in 0005, where it increases the velocity error of the van
  ([cause](#why-the-stationary-test-holds-the-van)).
- With `grouped`, DHM is better than HM at every `t*` over the whole scene on both
  drives. Without either option it falls below HM at long horizons.
- The results of the paper are still not reproduced: at `t* = 10` the F-measure is
  less than half of the reported one.

### Why the stationary test holds the van

One-off analysis on 0005 and 0017, not in the repository, with both options on.

The test wrongly held the van at rest in 5 of 72 scan pairs, all beyond 22 m. Each
time the van moved about 0.75 m, and at most 8 % of its clusters lay where something
was occupied one scan earlier. But no more than 3.7 % lay in space **observed as
free**, below the threshold of 5 %. Every wrong hold enters the Kalman filter as a
measured velocity of zero.

Free space is sampled along 5000 rays per scan, so its points thin out with range,
while the test looks for one within `r_c` = 0.25 m:

| Range of the van | Median distance to the closest free cluster | Wrong holds |
|---|---|---|
| below 22 m | 0.46 m | 0 of 36 |
| 22 to 30 m | 0.75 m | 2 of 11 |
| 30 to 45 m | 1.11 m | 3 of 25 |

Sampling more free points for the test only, with everything else unchanged, confirms
the cause. "Others" are the segments outside the moving labels above 0.5 m/s:

| Free points for the test | Van, wrong holds | Van, velocity error | Others, 0005 | Others, 0017 |
|---|---|---|---|---|
| 5000 rays, every 1 m (as used) | 5 | 0.35 / 1.10 | 16 % | 8 % |
| 5000 rays, every 0.25 m | 3 | 0.35 / 1.01 | 26 % | 14 % |
| 20000 rays, every 1 m | 0 | 0.35 / 0.69 | 29 % | 17 % |
| All rays, every 1 m | 0 | 0.35 / 0.69 | 37 % | 25 % |
| No test | 0 | 0.35 / 0.69 | 46 % | 35 % |

- With enough rays the van loses nothing compared with `grouped` alone.
- Denser free space also gives static structure more false evidence of motion, so the
  test stops less of it. The threshold is a share of all clusters, whether their place
  was observed or not, so its meaning depends on the density of the free points.
- The test treats missing evidence as rest. That is the underlying defect: these five
  cases had evidence for neither rest nor motion.
- The F-measure was not recomputed with denser free space. [Later results](#confirmed-rest-on-kitti)
  show that the wrong holds explain the decrease near moving objects in 0005, but not
  the one over the whole scene.

### Holding only confirmed objects at rest

`resting_share` ([description](deviations.md#options-for-segmentation-and-static-structure))
addresses this defect. It was developed on `configs/synthetic_2d_far.yaml`, a scene with
vehicles up to 43 m away, where free space is sampled along 72 of 1441 beams to imitate
the sparse free space of KITTI. The results below use 5 seeds that were not used to
choose the options (20 to 24) and a link distance of 2 r_c. KITTI was not used to
choose them; its results follow [below](#confirmed-rest-on-kitti).

Mean velocity error after five frames in m/s, from `scripts/evaluate_tracking.py`:

| Distant scene | None | `grouped` | + `moving_share` 0.05 | + `resting_share` 0.8 |
|---|---|---|---|---|
| Leaving vehicle, 7.5 m/s | 1.40 | 0.39 | 1.05 | 0.39 |
| Crossing vehicle, 7.5 m/s | 1.78 | 1.83 | 2.84 | 1.93 |
| Near vehicle, 4.5 m/s | 0.47 | 0.19 | 0.34 | 0.19 |
| Slow object, 1.5 m/s | 0.22 | 0.22 | 0.86 | 0.23 |
| Static objects | 1.89 | 1.88 | 0.00 | 0.08 |

In the original scene `resting_share` leaves the errors of the vehicles unchanged and
raises that of static objects from 0.02 to 0.08 (1.11 with `grouped` alone).

F-measure, `--link-ratio 2 --noise 0.001 --weight-decay incremental --density-check
same_class`:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **Distant scene, near moving objects** | | | | | | |
| HM | 0.771 | 0.447 | 0.321 | 0.215 | 0.117 | 0.055 |
| DHM | 0.800 | 0.771 | 0.712 | 0.666 | 0.599 | 0.549 |
| DHM, `grouped` | 0.802 | 0.777 | 0.721 | 0.676 | 0.609 | 0.555 |
| + `moving_share` | 0.769 | 0.733 | 0.645 | 0.578 | 0.500 | 0.438 |
| + `resting_share` | 0.796 | 0.771 | 0.715 | 0.666 | 0.600 | 0.543 |
| **Distant scene, whole scene** | | | | | | |
| HM | 0.852 | 0.767 | 0.722 | 0.680 | 0.649 | 0.634 |
| DHM | 0.866 | 0.851 | 0.813 | 0.778 | 0.723 | 0.694 |
| DHM, `grouped` | 0.868 | 0.855 | 0.820 | 0.786 | 0.731 | 0.700 |
| + `moving_share` | 0.857 | 0.843 | 0.808 | 0.780 | 0.740 | 0.718 |
| + `resting_share` | 0.866 | 0.855 | 0.829 | 0.806 | 0.767 | 0.746 |
| **Original scene, whole scene** | | | | | | |
| HM | 0.951 | 0.916 | 0.854 | 0.792 | 0.702 | 0.657 |
| DHM | 0.968 | 0.929 | 0.845 | 0.768 | 0.660 | 0.596 |
| DHM, `grouped` | 0.968 | 0.948 | 0.875 | 0.803 | 0.692 | 0.628 |
| + `moving_share` | 0.970 | 0.951 | 0.892 | 0.839 | 0.765 | 0.736 |
| + `resting_share` | 0.970 | 0.951 | 0.892 | 0.838 | 0.763 | 0.734 |

- The distant scene reproduces the defect: `moving_share` alone lowers the F-measure
  near moving objects, by 0.12 at `t* = 10`. `resting_share` recovers most of it.
- Near moving objects, it stays up to 0.012 below `grouped` alone. Vehicles seen from
  the side slide along themselves, so most of their places stay occupied and some are
  still held at rest.
- Requiring the confirmation in only one of the compared frames left slow objects
  held at rest, even with a share of 0.95.
- Counting only observed places in `moving_share` made no further difference, so this
  was not added.
- Static structure in KITTI is less regular than these walls, so fewer of its places
  may be confirmed and more spurious motion may remain there.

### Confirmed rest on KITTI

Same protocol as [before](#the-same-options-on-kitti), one random seed, with the values
fixed on synthetic data (0.05, 0.8, 4 earlier frames). All rows use `grouped`. The
drives are not independent test data, because the defect was found on 0005.

| F-measure at t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0017, near moving objects** | | | | | | |
| `grouped` | 0.787 | 0.740 | 0.684 | 0.565 | 0.398 | 0.298 |
| + `moving_share` | 0.787 | 0.740 | 0.683 | 0.565 | 0.395 | 0.291 |
| + `resting_share` | 0.787 | 0.740 | 0.684 | 0.566 | 0.398 | 0.298 |
| **0005, near moving objects** | | | | | | |
| `grouped` | 0.713 | 0.681 | 0.601 | 0.499 | 0.347 | 0.277 |
| + `moving_share` | 0.709 | 0.674 | 0.585 | 0.481 | 0.330 | 0.272 |
| + `resting_share` | 0.713 | 0.680 | 0.598 | 0.495 | 0.344 | 0.280 |
| **0017, whole scene** | | | | | | |
| HM | 0.681 | 0.660 | 0.606 | 0.583 | 0.571 | 0.566 |
| `grouped` | 0.743 | 0.741 | 0.724 | 0.696 | 0.638 | 0.598 |
| + `moving_share` | 0.751 | 0.751 | 0.741 | 0.722 | 0.673 | 0.640 |
| + `resting_share` | 0.751 | 0.751 | 0.740 | 0.721 | 0.671 | 0.638 |
| **0005, whole scene** | | | | | | |
| HM | 0.762 | 0.752 | 0.723 | 0.700 | 0.654 | 0.621 |
| `grouped` | 0.809 | 0.802 | 0.776 | 0.743 | 0.692 | 0.656 |
| + `moving_share` | 0.807 | 0.801 | 0.775 | 0.739 | 0.681 | 0.647 |
| + `resting_share` | 0.806 | 0.800 | 0.774 | 0.736 | 0.678 | 0.643 |

Velocities after five scans, from a one-off script that is not in the repository:

| | `grouped` | + `moving_share` | + `resting_share` |
|---|---|---|---|
| 0005, van: wrong holds | 0 of 72 | 5 of 72 | 0 of 72 |
| 0005, van: median / mean error (m/s) | 0.35 / 0.69 | 0.35 / 1.10 | 0.35 / 0.69 |
| 0017, others above 0.5 m/s | 35 % | 8 % | 13 % |
| 0005, others above 0.5 m/s | 46 % | 16 % | 32 % |

- `resting_share` removes the wrong holds, and the F-measure near moving objects is
  within 0.004 of `grouped` alone again.
- Over the whole scene the stationary test helps in 0017 (0.638 against 0.598 at
  `t* = 10`), but in 0005 it stays below `grouped` alone (0.643 against 0.656), although
  it halts part of the spurious motion. `resting_share` does not change that, so the
  wrong holds of the van are not the reason. The reason is unknown; 0005 is the drive
  with a moving sensor.
- No setting is best on both drives. The paper is still not reproduced: at `t* = 10`
  the best values near moving objects are 0.298 and 0.280, against 0.649 and 0.625.

## Smallest object `n_c`

The paper drops objects with fewer than `n_c` clusters as noise but does not give the
value. The default of 3 is an arbitrary choice. `--min-clusters` overrides it. Dropped
clusters are not added to `H_a` either, so `n_c` changes both which objects get a motion
and which occupied clusters are in the map.

"With options" is `--link-ratio 2 --noise 0.001 --weight-decay incremental
--density-check same_class --matching grouped`. The far scene is
`synthetic_2d_far`. Share of the occupied clusters of one scan that is dropped:

| `n_c` = | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| **With options (link distance `2 r_c`)** | | | | | |
| Synthetic | 0 % | 0 % | 0 % | 0 % | 19 % |
| Synthetic, far | 0 % | 3 % | 3 % | 6 % | 14 % |
| 0017 | 0 % | 2 % | 4 % | 10 % | 20 % |
| 0005 | 0 % | 2 % | 3 % | 5 % | 9 % |
| **Literal (link distance `r_c`)** | | | | | |
| Synthetic | 0 % | 8 % | 32 % | 49 % | 76 % |
| Synthetic, far | 0 % | 18 % | 43 % | 78 % | 89 % |
| 0017 | 0 % | 22 % | 37 % | 57 % | 69 % |
| 0005 | 0 % | 8 % | 14 % | 23 % | 31 % |

### Synthetic data

F-measure in the dynamic areas, five random seeds:

| F-measure at t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **Synthetic, with options** | | | | | | |
| HM | 0.941 | 0.811 | 0.609 | 0.419 | 0.115 | 0.011 |
| `n_c` = 1 | 0.956 | 0.888 | 0.698 | 0.469 | 0.086 | 0.016 |
| `n_c` = 3 | 0.955 | 0.887 | 0.700 | 0.474 | 0.091 | 0.016 |
| `n_c` = 5 | 0.955 | 0.887 | 0.697 | 0.477 | 0.097 | 0.016 |
| `n_c` = 10 | 0.955 | 0.887 | 0.695 | 0.470 | 0.093 | 0.015 |
| `n_c` = 20 | 0.943 | 0.873 | 0.698 | 0.467 | 0.088 | 0.014 |
| **Synthetic, far, with options** | | | | | | |
| HM | 0.776 | 0.451 | 0.324 | 0.219 | 0.118 | 0.055 |
| `n_c` = 1 | 0.785 | 0.743 | 0.674 | 0.570 | 0.486 | 0.419 |
| `n_c` = 3 | 0.807 | 0.773 | 0.733 | 0.681 | 0.616 | 0.560 |
| `n_c` = 5 | 0.808 | 0.775 | 0.733 | 0.683 | 0.614 | 0.558 |
| `n_c` = 10 | 0.806 | 0.771 | 0.728 | 0.674 | 0.605 | 0.540 |
| `n_c` = 20 | 0.654 | 0.617 | 0.547 | 0.479 | 0.427 | 0.390 |
| **Synthetic, literal** | | | | | | |
| `n_c` = 1 | 0.918 | 0.284 | 0.173 | 0.277 | 0.039 | 0.000 |
| `n_c` = 3 | 0.920 | 0.314 | 0.201 | 0.314 | 0.056 | 0.000 |
| `n_c` = 5 | 0.930 | 0.374 | 0.232 | 0.364 | 0.077 | 0.000 |
| `n_c` = 10 | 0.910 | 0.611 | 0.398 | 0.443 | 0.103 | 0.000 |
| `n_c` = 20 | 0.882 | 0.763 | 0.533 | 0.442 | 0.090 | 0.000 |
| **Synthetic, far, literal** | | | | | | |
| `n_c` = 1 | 0.389 | 0.455 | 0.305 | 0.050 | 0.025 | 0.001 |
| `n_c` = 3 | 0.402 | 0.461 | 0.309 | 0.104 | 0.018 | 0.000 |
| `n_c` = 5 | 0.424 | 0.478 | 0.326 | 0.101 | 0.025 | 0.000 |
| `n_c` = 10 | 0.479 | 0.519 | 0.337 | 0.106 | 0.061 | 0.005 |
| `n_c` = 20 | 0.347 | 0.340 | 0.256 | 0.105 | 0.083 | 0.018 |

- With the options, 3, 5 and 10 are close to each other. In the far scene 1 and 20 are
  clearly worse.
- With the literal settings a larger `n_c` often helps, but no value makes DHM better
  than HM at `t* = 1` in the first scene. The segments are small there, so a large `n_c`
  removes most of the occupied clusters.

### KITTI

Same protocol as [before](#the-same-options-on-kitti), with the options. Rows are means
over three random seeds, except those marked with (1), which are one seed.

| F-measure at t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0017, near moving objects** | | | | | | |
| `n_c` = 1 (1) | 0.785 | 0.737 | 0.680 | 0.566 | 0.394 | 0.294 |
| `n_c` = 3 | 0.781 | 0.740 | 0.678 | 0.567 | 0.387 | 0.299 |
| `n_c` = 5 | 0.782 | 0.739 | 0.676 | 0.555 | 0.367 | 0.291 |
| `n_c` = 10 | 0.780 | 0.732 | 0.673 | 0.554 | 0.360 | 0.281 |
| `n_c` = 20 (1) | 0.786 | 0.734 | 0.677 | 0.550 | 0.392 | 0.310 |
| **0005, near moving objects** | | | | | | |
| `n_c` = 1 (1) | 0.712 | 0.677 | 0.596 | 0.492 | 0.337 | 0.272 |
| `n_c` = 3 | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.277 |
| `n_c` = 5 | 0.718 | 0.687 | 0.604 | 0.501 | 0.342 | 0.281 |
| `n_c` = 10 | 0.720 | 0.689 | 0.606 | 0.498 | 0.339 | 0.281 |
| `n_c` = 20 (1) | 0.720 | 0.691 | 0.612 | 0.521 | 0.367 | 0.302 |
| **0017, whole scene** | | | | | | |
| HM (1) | 0.681 | 0.660 | 0.606 | 0.583 | 0.571 | 0.566 |
| `n_c` = 1 (1) | 0.741 | 0.737 | 0.718 | 0.689 | 0.631 | 0.591 |
| `n_c` = 3 | 0.743 | 0.741 | 0.725 | 0.699 | 0.642 | 0.604 |
| `n_c` = 5 | 0.742 | 0.741 | 0.725 | 0.698 | 0.640 | 0.601 |
| `n_c` = 10 | 0.740 | 0.738 | 0.720 | 0.694 | 0.636 | 0.597 |
| `n_c` = 20 (1) | 0.737 | 0.734 | 0.717 | 0.690 | 0.633 | 0.594 |
| **0005, whole scene** | | | | | | |
| HM (1) | 0.762 | 0.752 | 0.723 | 0.700 | 0.654 | 0.621 |
| `n_c` = 1 (1) | 0.807 | 0.800 | 0.773 | 0.741 | 0.688 | 0.652 |
| `n_c` = 3 | 0.809 | 0.803 | 0.777 | 0.745 | 0.696 | 0.659 |
| `n_c` = 5 | 0.812 | 0.805 | 0.779 | 0.748 | 0.699 | 0.662 |
| `n_c` = 10 | 0.813 | 0.806 | 0.780 | 0.750 | 0.700 | 0.665 |
| `n_c` = 20 (1) | 0.813 | 0.806 | 0.780 | 0.750 | 0.698 | 0.664 |

The one-seed rows should be compared with `n_c` = 3 of the same seed. At `t* = 10` that
is 0.298 (0017) and 0.277 (0005) near moving objects, and 0.598 and 0.656 over the whole
scene.

- No value is best everywhere. From 3 to 10 the means over the whole scene differ by at
  most 0.007. The sign is opposite on the two drives and the same for all three seeds at
  `t* = 10`: a larger `n_c` is slightly worse in 0017 and slightly better in 0005.
- Near moving objects in 0017, 5 and 10 are lower than 3 from `t* = 5` on, mostly
  because of one seed (up to 0.062 lower at `t* = 8`).
- A larger `n_c` raises the precision and lowers the recall, as expected when occupied
  clusters are removed. Over the whole of 0017 at `t* = 0` (seed 0), going from 3 to 20
  changes the precision from 0.594 to 0.608 and the recall from 0.992 to 0.933.
- With the literal settings (one seed, 3 against 10) DHM stays far below HM from
  `t* = 1` on: at `t* = 10` over the whole scene 0.094 against 0.120 in 0017 and 0.054
  against 0.058 in 0005.

To separate the two effects, a one-off script that is not in the repository kept objects
below 10 clusters in the map but gave them no motion (three seeds, `t* = 10`):

| | `n_c` = 3 | `n_c` = 10 | 3, but no motion below 10 |
|---|---|---|---|
| 0017, near moving objects | 0.299 | 0.281 | 0.292 |
| 0005, near moving objects | 0.277 | 0.281 | 0.267 |
| 0017, whole scene | 0.604 | 0.597 | 0.610 |
| 0005, whole scene | 0.659 | 0.665 | 0.663 |

Without motion of small objects, the whole scene is slightly better on both drives and
the area near moving objects slightly worse, for every seed. Small objects are thus a
mixture of static structure with a wrong motion and parts of moving objects.

The default stays 3. Neither data set gives a reason to change it, and the two drives are
not independent test data. `n_c` does not explain the gap to the paper: with the options
no value gets above 0.310 near moving objects at `t* = 10`, against 0.649 and 0.625.

## Where the time of an update goes

`scripts/benchmark_update.py`, one process with nothing else running, on an AMD Ryzen 9
7945HX. The table shows the fifth and slowest of five updates in milliseconds (median
of 3 runs in 2D, a single run on KITTI). Updates start at frame 0, and at frame 64 in
0005 (`--start 64`). "With options" is `--link-ratio 2 --noise
0.001 --weight-decay incremental --density-check same_class --matching grouped`.

| ms | 2D, literal | 2D, with options | 0017, literal | 0017, with options | 0005, literal | 0005, with options |
|---|---|---|---|---|---|---|
| Clustering | 135 | 135 | 1137 | 1147 | 1092 | 1063 |
| Matching and ICP | 66 | 23 | 5849 | 1445 | 6313 | 1911 |
| Propagation | 4 | 1 | 981 | 220 | 792 | 189 |
| Adding hinges | 5 | 6 | 94 | 95 | 75 | 80 |
| Features | 109 | 85 | 3977 | 1814 | 12880 | 2146 |
| SGD | 158 | 153 | 7468 | 7337 | 8785 | 7400 |
| Other | 2 | 1 | 14 | 8 | 17 | 16 |
| **Total** | **479** | **405** | **19520** | **12066** | **29954** | **12804** |
| Points | 12238 | 12238 | 92865 | 92865 | 106534 | 106534 |
| Hinges | 16304 | 16262 | 244901 | 244632 | 199217 | 197160 |

The paper reports about 70 ms in 2D and 120 ms in 3D. The update times given for KITTI
further above were measured with up to 16 runs in parallel, which slows each of them
down by a factor of up to four.

- **SGD** takes about 60 % with the options. Its time grows with the number of hinges, not
  only with the data: the 3D map gains about 30000 to 50000 hinges per scan and none are
  removed.
- Inside SGD (0017, fifth update, stationary test on), 5.9 of 7.2 s go to operations on
  the whole weight vector: subtracting the gradient (0.95 s), L2 (0.96 s), and L1
  (4.0 s). A batch of 64 points touches only 1 % of the hinges. Regularizing the other
  hinges later, when they are next used, gives the same result up to rounding.
- **Features** are the largest stage for 0005 with the literal settings, because
  objects that are not observed again get wide hinges with many points in range.
- **ICP** aligns hundreds of small static objects with Python overhead for each one. The
  stationary test skips most of them (0.6 s instead of 1.4 s in 0017).
- **Clustering** is a Python loop over the seeds, with a constant time per scan.

### Delayed regularization in SGD

`train_sgd` now regularizes only the hinges that a batch reaches. The steps a hinge has
missed are applied together when it is next reached, and at the end of each epoch. The
same measurement as above, before and after the change:

| ms, fifth update | 2D, literal | 2D, with options | 0017, literal | 0017, with options | 0005, literal | 0005, with options |
|---|---|---|---|---|---|---|
| SGD before | 158 | 153 | 7468 | 7337 | 8785 | 7400 |
| SGD after | 109 | 84 | 1652 | 1077 | 6132 | 1378 |
| Update before | 479 | 405 | 19520 | 12066 | 29954 | 12804 |
| Update after | 414 | 325 | 13910 | 5838 | 27180 | 6695 |

The results are the same up to rounding. After five KITTI updates starting at frame 0,
for both drives and both settings, the weights differ by at most 8e-12 (the largest
weight is about 5), the same weights are exactly zero, and the predictions at `t* = 0`
for the held-out rays of the last scan differ by at most 2e-12. The F-measures above were
therefore not computed again.

The gain is small for 0005 with the literal settings, because wide hinges give each point
many nonzero features and the time then goes to these. With the options, computing the
features is now the slowest stage (1.8 to 2.1 s); matching, clustering and SGD take 1.0
to 1.9 s each.

### Grid search for the features

`gaussian_features` used a k-d tree query with one Euclidean radius per hinge, which
returns Python lists. It now bins the points into columns, sorts them by height within
each column, and reads the candidates of a hinge as runs of consecutive points inside the
bounding box of its ellipsoid. Hinges of similar size share a grid. The exact distance
test is unchanged. "Before" is the state with delayed regularization:

| ms, fifth update | 2D, literal | 2D, with options | 0017, literal | 0017, with options | 0005, literal | 0005, with options |
|---|---|---|---|---|---|---|
| Features before | 105 | 81 | 3990 | 1825 | 12590 | 2120 |
| Features after | 41 | 28 | 1702 | 898 | 3388 | 949 |
| Update before | 414 | 325 | 13910 | 5838 | 27180 | 6695 |
| Update after | 356 | 270 | 11724 | 4771 | 17889 | 5520 |

On the inputs of the fifth KITTI update, both versions keep exactly the same pairs of
points and hinges, and the values differ by at most 4e-16. After five updates from frame
0 with both drives and both settings, the weights differ by at most 8e-15, and the
predictions at `t* = 0` and `t* = 10` for a quarter of the held-out rays' points by at
most 3e-15. The F-measures above were therefore not computed again.

With the options, matching and ICP (1.4 to 1.8 s) is now the slowest stage, followed by
SGD and clustering (1.0 to 1.4 s each).

### Aligning all objects at once

`sparse_icp` now takes all matched objects of a frame, with their points in one array,
instead of one object per call. "Before" is the state with the grid search:

| ms, fifth update | 2D, literal | 2D, with options | 0017, literal | 0017, with options | 0005, literal | 0005, with options |
|---|---|---|---|---|---|---|
| Matching and ICP before | 64 | 21 | 6116 | 1400 | 6405 | 1832 |
| Matching and ICP after | 23 | 11 | 626 | 381 | 1650 | 700 |
| Update before | 356 | 270 | 11724 | 4771 | 17889 | 5520 |
| Update after | 322 | 253 | 6154 | 3895 | 12866 | 4259 |

The results are bit for bit the same. This holds for the transforms of every object in
four updates with both drives and both settings, and for the whole map and its
predictions at `t* = 0` and `t* = 10` after five updates.

**Motion of small objects depends on rounding.** A first version that added numbers in
another order was a little faster, but moved some clusters by more than 1 mm, and up to
2.3 m, in 2 to 5 % (0017) and 6 to 11 % (0005) of the objects with the options,
and in 9 to 16 % with the literal settings. The previous code is just as sensitive:
changing its input by 1e-14 m moves about as many objects by as much. Most of them have
only 3 to 5 clusters in one of the frames, and ICP then settles on other pairs. Their
estimated motion therefore carries little information, whichever version is used.

With the options, SGD and clustering (1.0 to 1.3 s each) are now the slowest stages,
followed by the features (0.9 s).

### Clustering without a loop over the seeds

`quick_means` visited one seed after the other. It now finds all pairs of points within
the outer radius at once, chooses the seeds in a few rounds (a point is a seed if every
earlier point within the inner radius is ruled out), and computes the statistics of all
clusters together. "Before" is the state with all objects aligned at once:

| ms, fifth update | 2D, literal | 2D, with options | 0017, literal | 0017, with options | 0005, literal | 0005, with options |
|---|---|---|---|---|---|---|
| Clustering before | 132 | 127 | 1127 | 1160 | 1035 | 1016 |
| Clustering after | 11 | 11 | 170 | 190 | 237 | 235 |
| Update before | 322 | 253 | 6154 | 3895 | 12866 | 4259 |
| Update after | 197 | 137 | 5147 | 2728 | 12147 | 3512 |

The results are bit for bit the same: the clusters of the occupied and the free points of
one scan of each drive and of the synthetic scene with three sets of radii, and the whole
map and its predictions at `t* = 0` and `t* = 10` after five KITTI updates with both
settings. The pairs are held in memory (about 3 million for a KITTI scan), which would
become a problem for clouds with thousands of points within one radius.

Compared to the first measurement, an update with the options takes a third of the time in
2D and about a quarter on KITTI. The slowest stages are now SGD (1.0 to 1.4 s) and the
features (0.9 s); with the literal settings also the propagation of the many objects
(0.8 to 1.0 s).

### Compiling the SGD loop

Each batch needs the weights left by the one before, so this loop cannot be replaced by
array operations. It is now compiled with Numba, a new dependency, and runs on one
thread. The algorithm is unchanged. "Before" is the state with the new clustering:

| ms, fifth update | 2D, literal | 2D, with options | 0017, literal | 0017, with options | 0005, literal | 0005, with options |
|---|---|---|---|---|---|---|
| SGD before | 111 | 81 | 1618 | 1009 | 6043 | 1372 |
| SGD after | 25 | 18 | 523 | 299 | 1563 | 441 |
| Update before | 197 | 137 | 5147 | 2728 | 12147 | 3512 |
| Update after | 110 | 78 | 4079 | 1975 | 7680 | 2647 |

After five KITTI updates with both drives and both settings, the weights differ by at most
1.1e-12, the same weights are exactly zero, and the predictions at `t* = 0` and `t* = 10`
for a quarter of the held-out rays' points differ by at most 3e-13. Clusters and motion
models are bit for bit the same, because they do not depend on the weights.

Compiling takes about 0.6 s at the first training of every process. It is not included in
the table and not cached between runs.

In 2D, an update with the options now takes about as long as in the paper (78 ms against
about 70 ms, on other data and another machine). On KITTI it takes 16 to 22 times as long.
The features (0.8 to 1.0 s) and matching with ICP (0.4 to 0.7 s) are the slowest stages.

### Compiling the features

The grid search and the distances are now one loop compiled with Numba, on one thread,
which writes the sparse matrix directly. `Sigma + P` is also computed for all objects at
once. "Before" is the state with the compiled SGD loop:

| ms, fifth update | 2D, literal | 2D, with options | 0017, literal | 0017, with options | 0005, literal | 0005, with options |
|---|---|---|---|---|---|---|
| Features before | 41 | 29 | 1677 | 835 | 3323 | 969 |
| Features after | 35 | 26 | 649 | 437 | 1329 | 475 |
| Update before | 110 | 78 | 4079 | 1975 | 7680 | 2647 |
| Update after | 107 | 77 | 3086 | 1649 | 5768 | 2165 |

The results are bit for bit the same, for the features of the fifth KITTI update and for
the whole map and its predictions at `t* = 0` and `t* = 10` after five updates, with both
drives and both settings. Compiling both loops takes about 1 s per process.

With the options, a KITTI update now takes 14 to 18 times as long as in the paper. No
single stage dominates any more: matching with ICP (0.4 to 0.7 s), features and SGD (0.3
to 0.5 s each), and clustering and propagation (0.2 to 0.3 s each). With the literal
settings, propagation (0.8 to 1.0 s) is among the slowest, because it handles one object
at a time.

### Faster propagation and features on several threads

Three changes, none of which affects the results:

- **Propagation** searched all hinges once per object. The hinges are now sorted by object
  first, and each object takes its own range.
- **Adding hinges** builds a simpler k-d tree, which has the same distances.
- **Features** can be computed on several threads (`threads` in `configs/static_map.yaml`, or
  `--threads`). The hinges are split into parts that are written to separate places. The
  default is one thread, because the evaluations already run many processes at once.

"Before" is the state above, measured again on the same day (median of 3 runs):

| ms, fifth update | 2D, literal | 2D, with options | 0017, literal | 0017, with options | 0005, literal | 0005, with options |
|---|---|---|---|---|---|---|
| Propagation before | 4 | 1 | 988 | 208 | 787 | 181 |
| Propagation after | 2 | 1 | 56 | 21 | 56 | 27 |
| Adding hinges before | 5 | 5 | 91 | 88 | 84 | 74 |
| Adding hinges after | 5 | 5 | 76 | 72 | 62 | 60 |
| Features before | 34 | 26 | 607 | 431 | 1350 | 460 |
| Features after, 4 threads | 24 | 20 | 281 | 228 | 644 | 227 |
| **Update before** | 104 | 75 | 3039 | 1593 | 5809 | 2112 |
| **Update after** | 101 | 71 | 2026 | 1402 | 4680 | 1898 |
| **Update after, 4 threads** | 92 | 68 | 1744 | 1208 | 4226 | 1729 |

Predictions propagate the map once per step, so distant ones gain most. Predicting the
held-out rays of one scan at `t* = 10` with the options takes 1.7 s instead of 4.3 s in 0017,
and 1.8 s instead of 3.7 s in 0005, on one thread.

The results are bit for bit the same with 1, 4, and 8 threads: the whole map and its
predictions at `t* = 0` and `t* = 10` after five updates, for 0017 from frame 0, 0005 from
frames 0 and 64, and the synthetic scene, with both settings.

With the options, a KITTI update takes 12 to 16 times as long as in the paper on one thread,
and 10 to 14 times on four. Matching with ICP is now the slowest stage in 0005 (0.7 s); in
0017 it is close to the features (0.4 s each).

Tried without adding it to the code:

- Compiling the alignment inside ICP would save another 0.2 to 0.3 s per update, but moves 6
  of 166 (0017) and 12 of 171 (0005) objects by more than 1 mm, and up to 1.2 m, because
  small objects depend on rounding as described above.
- Splitting ICP over Python threads makes it 2 to 10 times slower.

## Independent check on drives 0018 and 0060

The options were designed on drives 0005 and 0017. This section tests them on two
drives of 2011_09_26 that were not used before. **The protocol below was written before
any score was computed on these drives**; only the labels and poses had been looked at.

| | 0018 | 0060 |
|---|---|---|
| Scans | 270 | 78 |
| Sensor | moving, 52 m path | static |
| Labels / labels that moved | 15 / 14 | 4 / 3 |
| Labels that moved, by class | 11 cars, 2 vans, 1 truck | 1 car, 1 cyclist, 1 pedestrian |
| Scans without a moving label | 29 | 1 |
| Interval of starting scans | 8 (29 runs) | 4 (16 runs) |

- The intervals are those of the earlier drive with the same kind of sensor (0005 and
  0017).
- Three random seeds (0, 1, 2), near moving objects and over the whole scene.
- Two settings, both fixed: literal (the defaults), and "options", which is
  `--link-ratio 2 --noise 0.001 --weight-decay incremental --density-check same_class
  --matching grouped`.
- Everything else is as in [KITTI predictions](#kitti-predictions).
- One run spans 15 scans, more than the interval, so the runs overlap and are not
  independent samples. 0060 has only three moving objects.

### Results

Means over the three seeds. HM is the same in both settings. The paper used other,
unnamed sequences and unpublished scoring areas, so its row is not directly comparable.

F-measure near moving objects:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0018, moving sensor** | | | | | | |
| HM | 0.838 | 0.580 | 0.282 | 0.129 | 0.071 | 0.120 |
| DHM, literal | 0.649 | 0.227 | 0.123 | 0.044 | 0.031 | 0.061 |
| DHM, options | 0.861 | 0.799 | 0.696 | 0.546 | 0.403 | 0.356 |
| Paper, DHM | 0.837 | | | | | 0.625 |
| **0060, static sensor** | | | | | | |
| HM | 0.638 | 0.553 | 0.328 | 0.046 | 0.002 | 0.009 |
| DHM, literal | 0.283 | 0.240 | 0.087 | 0.000 | 0.000 | 0.000 |
| DHM, options | 0.694 | 0.698 | 0.668 | 0.626 | 0.566 | 0.506 |
| Paper, DHM | 0.858 | | | | | 0.649 |

F-measure over the whole scene:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0018, moving sensor** | | | | | | |
| HM | 0.689 | 0.642 | 0.569 | 0.518 | 0.488 | 0.486 |
| DHM, literal | 0.322 | 0.285 | 0.208 | 0.123 | 0.101 | 0.101 |
| DHM, options | 0.742 | 0.728 | 0.684 | 0.634 | 0.584 | 0.552 |
| **0060, static sensor** | | | | | | |
| HM | 0.797 | 0.800 | 0.795 | 0.792 | 0.792 | 0.790 |
| DHM, literal | 0.457 | 0.403 | 0.324 | 0.095 | 0.091 | 0.091 |
| DHM, options | 0.857 | 0.854 | 0.847 | 0.843 | 0.834 | 0.824 |

- **The advantage of the options over HM carries over to both new drives.** It holds at
  every `t*`, in both areas, and for every seed.
- **The literal settings fail here too.** They are below HM at every `t*` on both
  drives and in both areas.
- **The results of the paper are still not reproduced.** At `t* = 10` near moving
  objects the options reach 0.356 and 0.506, against 0.625 and 0.649.
- Seeds differ by at most 0.037 in the F-measure of the options near moving objects and
  0.014 over the whole scene. This covers the random choices in training only, not the
  choice of drives or objects.
- The area near moving objects in 0060 has only 374 to 568 occupied test points per
  `t*`, summed over all runs (12,460 to 15,657 in 0018), and three moving objects. Its
  scores are therefore much less certain than the spread over seeds suggests.
- The options were tested together. This does not show which of them matter.

## Effect of each option

So far the five options were only tested together on all four drives. Here each one is
set back to the value of the paper while the others stay on. **The protocol below was
written before any of these scores were computed**, except for "full" on 0018 and 0060,
which is taken from [above](#independent-check-on-drives-0018-and-0060).

| Name | Option left out | Value used instead |
|---|---|---|
| `full` | none | - |
| `no_link` | `--link-ratio 2` | `r_c` |
| `no_noise` | `--noise 0.001` | `Q = R = r_c I` |
| `no_decay` | `--weight-decay incremental` | `paper` |
| `no_density` | `--density-check same_class` | `all` |
| `no_grouped` | `--matching grouped` | `closest` |

- Drives and intervals of starting scans: 0005 (8, 18 runs), 0017 (4, 12 runs), 0018
  (8, 29 runs), 0060 (4, 16 runs). Seeds 0, 1, and 2, near moving objects and over the
  whole scene. Everything else is as before.
- The main measure is the F-measure at `t* = 10`, separately for the two areas. The other
  `t*` are reported as well.
- Differences to `full` are taken for the same drive and seed. An effect is called
  consistent only if its sign is the same for all four drives and all three seeds.
- If `no_noise` and `no_decay` are both within 0.01 of `full` (mean over seeds, every
  drive), a setting without both is added, since each might replace the other. The
  threshold is an arbitrary choice.
- Leaving out one option at a time does not show how the options interact.

### Results of leaving out options

All 66 evaluations finished. Change of the F-measure at `t* = 10` when an option is left
out (setting minus `full`), means over three seeds:

| | 0005 | 0017 | 0018 | 0060 | Consistent |
|---|---|---|---|---|---|
| **Near moving objects** | | | | | |
| `no_link` | -0.041 | -0.120 | -0.054 | -0.118 | yes |
| `no_noise` | -0.190 | -0.169 | -0.220 | -0.434 | yes |
| `no_decay` | -0.117 | -0.294 | -0.293 | -0.482 | yes |
| `no_density` | -0.001 | -0.011 | -0.010 | -0.013 | no |
| `no_grouped` | -0.039 | -0.090 | -0.013 | -0.045 | yes |
| **Whole scene** | | | | | |
| `no_link` | -0.030 | -0.058 | -0.063 | -0.014 | yes |
| `no_noise` | -0.377 | -0.392 | -0.389 | -0.405 | yes |
| `no_decay` | -0.358 | -0.390 | -0.324 | -0.516 | yes |
| `no_density` | +0.001 | +0.001 | +0.000 | +0.001 | no |
| `no_grouped` | -0.085 | -0.081 | -0.085 | -0.193 | yes |

- **Four of the five options have a consistent effect**: the smaller noise, the
  incremental decay, the link distance of `2 r_c`, and the grouped matching. Leaving out
  any of them lowers the score at `t* = 10` on every drive, in both areas, and for every
  seed.
- **The noise and the decay matter most.** Without either one, DHM falls below HM over
  the whole scene at `t* = 10` on all four drives. The setting without both was not
  added, because neither is close to `full`.
- The noise matters at every `t*`, already at 0: with `Q = R = r_c I` the precision
  is low, 0.09 to 0.28 over the whole scene at `t* = 10` against 0.47 to 0.74.
- The decay matters at long horizons only. **At short ones the decay of the paper is
  better over the whole scene**: at `t* = 1` by 0.023 to 0.032, on every drive and for
  every seed. From `t* = 5` on it is worse everywhere, because the recall drops.
- Without the grouped matching, DHM also falls below HM over the whole scene at `t* = 10`
  on all four drives. The link distance has a smaller effect there (0.014 to 0.063).
- **`same_class` makes almost no difference.** At `t* = 10` leaving it out changes the
  mean by at most 0.013 near moving objects and 0.001 over the whole scene, without a
  consistent sign.
- The size of the effects is that of leaving one option out while the others are on. It
  does not add up over options, and says nothing about an option used alone.
- No default was changed. If options are changed because of this section, 0018 and
  0060 are no longer independent test data for them.

F-measure near moving objects, means over three seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| HM | 0.659 | 0.446 | 0.180 | 0.128 | 0.081 | 0.071 |
| `full` | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.277 |
| `no_link` | 0.705 | 0.656 | 0.544 | 0.435 | 0.286 | 0.235 |
| `no_noise` | 0.302 | 0.246 | 0.170 | 0.134 | 0.102 | 0.087 |
| `no_decay` | 0.718 | 0.715 | 0.525 | 0.353 | 0.201 | 0.159 |
| `no_density` | 0.714 | 0.682 | 0.599 | 0.492 | 0.337 | 0.276 |
| `no_grouped` | 0.710 | 0.663 | 0.561 | 0.435 | 0.291 | 0.237 |
| **0017** | | | | | | |
| HM | 0.714 | 0.477 | 0.079 | 0.000 | 0.000 | 0.000 |
| `full` | 0.781 | 0.740 | 0.678 | 0.567 | 0.387 | 0.299 |
| `no_link` | 0.770 | 0.689 | 0.581 | 0.457 | 0.277 | 0.179 |
| `no_noise` | 0.403 | 0.380 | 0.347 | 0.250 | 0.132 | 0.130 |
| `no_decay` | 0.790 | 0.760 | 0.315 | 0.031 | 0.006 | 0.005 |
| `no_density` | 0.782 | 0.737 | 0.668 | 0.551 | 0.376 | 0.288 |
| `no_grouped` | 0.770 | 0.689 | 0.600 | 0.468 | 0.298 | 0.209 |
| **0018** | | | | | | |
| HM | 0.838 | 0.580 | 0.282 | 0.129 | 0.071 | 0.120 |
| `full` | 0.861 | 0.799 | 0.696 | 0.546 | 0.403 | 0.356 |
| `no_link` | 0.855 | 0.772 | 0.639 | 0.490 | 0.338 | 0.302 |
| `no_noise` | 0.610 | 0.512 | 0.334 | 0.205 | 0.135 | 0.136 |
| `no_decay` | 0.862 | 0.777 | 0.339 | 0.074 | 0.025 | 0.063 |
| `no_density` | 0.860 | 0.790 | 0.679 | 0.526 | 0.388 | 0.346 |
| `no_grouped` | 0.860 | 0.792 | 0.680 | 0.532 | 0.393 | 0.344 |
| **0060** | | | | | | |
| HM | 0.638 | 0.553 | 0.328 | 0.046 | 0.002 | 0.009 |
| `full` | 0.694 | 0.698 | 0.668 | 0.626 | 0.566 | 0.506 |
| `no_link` | 0.684 | 0.664 | 0.599 | 0.523 | 0.442 | 0.388 |
| `no_noise` | 0.257 | 0.245 | 0.195 | 0.126 | 0.090 | 0.072 |
| `no_decay` | 0.698 | 0.729 | 0.544 | 0.193 | 0.031 | 0.024 |
| `no_density` | 0.693 | 0.695 | 0.664 | 0.621 | 0.550 | 0.492 |
| `no_grouped` | 0.690 | 0.687 | 0.610 | 0.535 | 0.509 | 0.461 |

F-measure over the whole scene, means over three seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| HM | 0.762 | 0.752 | 0.724 | 0.700 | 0.655 | 0.621 |
| `full` | 0.809 | 0.803 | 0.777 | 0.745 | 0.696 | 0.659 |
| `no_link` | 0.811 | 0.801 | 0.765 | 0.727 | 0.669 | 0.630 |
| `no_noise` | 0.413 | 0.405 | 0.374 | 0.345 | 0.306 | 0.282 |
| `no_decay` | 0.813 | 0.832 | 0.781 | 0.617 | 0.362 | 0.301 |
| `no_density` | 0.810 | 0.803 | 0.777 | 0.745 | 0.696 | 0.660 |
| `no_grouped` | 0.793 | 0.758 | 0.703 | 0.661 | 0.609 | 0.574 |
| **0017** | | | | | | |
| HM | 0.681 | 0.660 | 0.606 | 0.583 | 0.571 | 0.566 |
| `full` | 0.743 | 0.741 | 0.725 | 0.699 | 0.642 | 0.604 |
| `no_link` | 0.734 | 0.725 | 0.692 | 0.654 | 0.587 | 0.546 |
| `no_noise` | 0.297 | 0.293 | 0.262 | 0.241 | 0.219 | 0.212 |
| `no_decay` | 0.748 | 0.773 | 0.692 | 0.516 | 0.275 | 0.214 |
| `no_density` | 0.743 | 0.741 | 0.724 | 0.698 | 0.642 | 0.605 |
| `no_grouped` | 0.708 | 0.686 | 0.652 | 0.620 | 0.559 | 0.522 |
| **0018** | | | | | | |
| HM | 0.689 | 0.642 | 0.569 | 0.518 | 0.488 | 0.486 |
| `full` | 0.742 | 0.728 | 0.684 | 0.634 | 0.584 | 0.552 |
| `no_link` | 0.734 | 0.714 | 0.650 | 0.589 | 0.525 | 0.489 |
| `no_noise` | 0.293 | 0.279 | 0.241 | 0.205 | 0.176 | 0.163 |
| `no_decay` | 0.747 | 0.751 | 0.630 | 0.452 | 0.272 | 0.228 |
| `no_density` | 0.742 | 0.727 | 0.681 | 0.631 | 0.582 | 0.552 |
| `no_grouped` | 0.707 | 0.674 | 0.610 | 0.553 | 0.498 | 0.467 |
| **0060** | | | | | | |
| HM | 0.797 | 0.800 | 0.795 | 0.792 | 0.792 | 0.790 |
| `full` | 0.857 | 0.854 | 0.847 | 0.843 | 0.834 | 0.824 |
| `no_link` | 0.855 | 0.853 | 0.845 | 0.836 | 0.822 | 0.811 |
| `no_noise` | 0.425 | 0.427 | 0.422 | 0.422 | 0.421 | 0.420 |
| `no_decay` | 0.859 | 0.880 | 0.867 | 0.774 | 0.450 | 0.308 |
| `no_density` | 0.857 | 0.854 | 0.847 | 0.843 | 0.834 | 0.825 |
| `no_grouped` | 0.828 | 0.786 | 0.730 | 0.692 | 0.646 | 0.631 |

## Why predictions get worse with the horizon

A diagnosis, not a change of the method. **The protocol below was written before any of
these scores were computed.** Only the drives on which the options were developed are
used: 0005 (interval 8, 18 runs) and 0017 (4, 12 runs), with seeds 0 to 2, near moving
objects. 0018 and 0060 are left out, so that they stay independent.

**Hypothesis:** the score drops because surfaces appear that were not visible in the five
training scans.

Two conditions use the same trained maps. `full` has all five options on. `label` replaces
the velocity of every moving object by that of its label just before predicting, and stops
all other objects. It uses the labels, so it is not a result of the method.

Occupied test points are divided into two groups:

- Points in the box of a moving label, grown by 0.1 m, are compared in the coordinates of
  that object, all others (background) in world coordinates. Training returns in moving
  boxes do not count for the background.
- A point is **seen** if a training return of the five scans lies within `r_c` = 0.25 m,
  otherwise **unseen**. At `t* = 0`, this holds for at least 0.999 of the points on objects,
  and for 0.996 (0005) and 0.952 (0017, only 62 points) of the background; no scores were
  computed for this check. The analysis is repeated with 0.5 m.

Free test points predicted as occupied are divided by the first rule that applies:

1. **Blur:** within 0.25 m of an actual return of the scored scan.
2. **Left behind:** within 0.25 m of a return of the five training scans, in the world.
3. **Displaced:** all others, by wrong motion or by spreading.

Criteria:

- `D` is `F(0) - F(10)`, and `D_seen` the same after removing the unseen points at every
  `t*`. The hypothesis explains the share `1 - D_seen / D`, from means over the seeds.
- With `full`, unseen surfaces are called a main cause if the share is at least 0.5 on
  both drives, and a minor one if it is below 0.2 on both. Otherwise the drives are
  described separately. Both thresholds are arbitrary choices.
- The results are only used if `full` reproduces the scores of the
  [option comparison](#effect-of-each-option) to three decimals and the groups add up to
  the total.

The hypothesis only explains missed points directly. Precision at `t* = 10` is also low
(0.20 in 0005 and 0.34 in 0017). Objects without a label count as background.

### Results of the diagnosis

All 90 runs finished. `full` reproduces precision, recall, and F-measure of the earlier
logs to three decimals for all six combinations of drive and seed, and the groups add up.

| Radius 0.25 m | 0005, `full` | 0005, `label` | 0017, `full` | 0017, `label` |
|---|---|---|---|---|
| Decline `D` | 0.438 | 0.386 | 0.483 | 0.352 |
| Decline without unseen points `D_seen` | 0.432 | 0.377 | 0.489 | 0.312 |
| **Share explained** | **0.014** | 0.025 | **-0.012** | 0.114 |
| Share explained, radius 0.5 m | 0.019 | 0.029 | -0.011 | 0.096 |

**Unseen surfaces are a minor cause** by the criterion above: the share is below 0.2 on
both drives, for every seed, and with both radii.

Means over the seeds, radius 0.25 m. The recall of unseen points is pooled over seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| F-measure, `full` | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.277 |
| F-measure, `full`, seen points only | 0.714 | 0.682 | 0.600 | 0.497 | 0.339 | 0.283 |
| Unseen share of occupied points | 0.001 | 0.003 | 0.032 | 0.051 | 0.127 | 0.180 |
| Recall of seen points, `full` | 0.995 | 0.986 | 0.910 | 0.775 | 0.576 | 0.509 |
| Recall of unseen points, `full` | 0.750 | 0.400 | 0.428 | 0.213 | 0.196 | 0.104 |
| F-measure, `label` | 0.715 | 0.687 | 0.613 | 0.524 | 0.387 | 0.328 |
| **0017** | | | | | | |
| F-measure, `full` | 0.781 | 0.740 | 0.678 | 0.567 | 0.387 | 0.299 |
| F-measure, `full`, seen points only | 0.781 | 0.739 | 0.685 | 0.536 | 0.359 | 0.293 |
| Unseen share of occupied points | 0.001 | 0.042 | 0.076 | 0.241 | 0.257 | 0.265 |
| Recall of seen points, `full` | 0.996 | 0.951 | 0.825 | 0.648 | 0.388 | 0.290 |
| Recall of unseen points, `full` | 0.889 | 0.652 | 0.357 | 0.563 | 0.346 | 0.196 |
| F-measure, `label` | 0.781 | 0.742 | 0.722 | 0.622 | 0.517 | 0.429 |

Free test points predicted as occupied, per seed (mean):

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005, `full`**: blur | 1639 | 1611 | 1497 | 1345 | 1040 | 795 |
| left behind | 294 | 565 | 355 | 325 | 261 | 252 |
| displaced | 369 | 482 | 1371 | 2193 | 3589 | 4632 |
| **0005, `label`**: displaced | 369 | 470 | 1180 | 1745 | 2649 | 3337 |
| **0017, `full`**: blur | 756 | 709 | 523 | 410 | 208 | 163 |
| left behind | 165 | 322 | 391 | 257 | 163 | 121 |
| displaced | 197 | 231 | 363 | 687 | 872 | 865 |
| **0017, `label`**: displaced | 197 | 235 | 293 | 477 | 418 | 453 |

- Unseen points do become common, 18 % and 27 % of the occupied points at `t* = 10`, and
  are missed more often. But seen surfaces are lost as well: their recall falls to 0.51
  and 0.29. Removing the unseen points therefore hardly changes the decline.
- **The false positives shift from blur to displaced occupancy**, which grows by a factor
  of 13 in 0005 and 4 in 0017, and is 82 % and 75 % of all false positives at `t* = 10`.
- With the label velocities and everything else at rest, displaced points at `t* = 10`
  fall by 28 % in 0005 and 48 % in 0017. Many remain, mostly in 0005. This group does
  not separate a wrong position from spreading by the growing `P`, so spreading is a
  possible reason that was not tested.
- Not planned in the protocol: with the precision of `t* = 0` but the recall of `t* = 10`,
  the F-measure would be 0.489 in 0005 and 0.375 in 0017; the other way round 0.337
  and 0.509. The loss of precision weighs more in 0005, that of recall in 0017.
- In 0017 all but one of the background points from `t* = 3` on are unseen (seed 0). They
  may belong to vehicles without a label; this was not checked.
- `label` is a new implementation (a track follows a label if at least half of its
  hinges lie in the box) on top of `grouped`, so its scores differ from the
  [earlier diagnosis](#causes-of-the-decline) with label velocities.

The scripts were one-off and are not in the repository.

## Does spreading by `P` cause the decline?

A diagnosis, not a change of the method. **The protocol below was written before any of
these scores were computed.** Data and scoring are those of the
[previous section](#why-predictions-get-worse-with-the-horizon): drives 0005 and 0017,
seeds 0 to 2, near moving objects. 0018 and 0060 are left out again.

**Hypothesis:** the score drops because `P` grows while predicting, which spreads the
predicted occupancy.

`P` widens the kernels and also makes the weights decay, so each is stopped separately.
All settings use the same trained map and move the objects in the same way:

| Name | `P` in the kernels | Weights |
|---|---|---|
| `full` | grows at every step | decay at every step |
| `no_spread` | kept from the last training scan | decay at every step |
| `no_fade` | grows at every step | kept from the last training scan |
| `neither` | kept | kept |

Each is computed with the estimated velocities and, as a diagnosis that uses the labels,
with the label velocities and all other objects at rest.

From the Kalman equations alone, the standard deviation of the position in `P` grows
from 0.063 m at `t* = 0` to 0.133 m at 10 for an object observed in all five scans. Every
hinge already has at least 0.1 m.

Criteria:

- With `D = F(0) - F(10)` from means over the seeds, spreading explains the share
  `1 - D(no_spread) / D(full)`, with the estimated velocities. It is called a main cause if the
  share is at least 0.5 on both drives, and a minor one if it is below 0.2 on both. Otherwise
  the drives are described separately. The thresholds are arbitrary choices.
- The same share is given for `no_fade` and `neither`.
- "Displaced" false positives are also divided by their distance to the closest actual
  return of the scored scan: 0.25 to 0.5 m, 0.5 to 1 m, and above 1 m. Close ones point to
  spreading or small position errors, distant ones to large errors or wrong objects.
- The results are only used if the counts of `full` are identical to those of the previous
  section, for both kinds of velocities, and all four settings agree at `t* = 0`.

The `P` accumulated during training and the minimum width are not changed, so only the
growth while predicting is tested.

### Results of the spreading test

All 90 runs finished. For both kinds of velocities, `full` has exactly the counts of the
previous section, and the four settings agree at `t* = 0`.

**Spreading while predicting is a minor cause** by the criterion above: it explains 0.032
of the decline in 0005 and -0.137 in 0017. In 0017 the score is lower without it.

- Stopping the spreading makes fewer points occupied. This raises the precision and lowers
  the recall at `t* = 10` on both drives; the gain is slightly larger in 0005 and the loss in
  0017.
- Stopping the decay does the opposite. It helps in 0017 (0.353 against 0.299 at
  `t* = 10`) and hurts in 0005 (0.256 against 0.277). Stopping both explains 0.006 and 0.043
  of the decline.
- `P` thus mostly trades precision against recall. No setting explains more
  than about 0.2 of the decline, with either kind of velocities.
- Stopping the spreading does remove 34 % (0005) and 42 % (0017) of the displaced false
  positives at `t* = 10`, but the recall lost with it cancels most or all of the gain.
- **Most displaced false positives are far from any surface.** At `t* = 10` with `full`,
  68 % of them in 0005 and 82 % in 0017 are more than 0.5 m from any actual return (22 %
  and 57 % more than 1 m); with the label velocities it is still 60 % and 59 %. This
  suggests occupancy in the wrong place, which spreading then enlarges. Which objects it
  belongs to was not examined.
- The better score of `no_fade` in 0017 is no reason to change the method: it does not
  hold on both drives, and both were used for development.

Share of the decline explained, from means over the seeds (range of the seeds):

| | 0005, estimated | 0005, label | 0017, estimated | 0017, label |
|---|---|---|---|---|
| Decline of `full` | 0.438 | 0.386 | 0.483 | 0.352 |
| `no_spread` | +0.032 (+0.026 to +0.040) | +0.069 (+0.066 to +0.075) | -0.137 (-0.169 to -0.112) | -0.170 (-0.177 to -0.161) |
| `no_fade` | -0.047 (-0.055 to -0.042) | -0.083 (-0.087 to -0.078) | +0.113 (+0.095 to +0.129) | +0.200 (+0.187 to +0.207) |
| `neither` | +0.006 (+0.002 to +0.011) | -0.001 (-0.005 to +0.003) | +0.043 (+0.040 to +0.049) | +0.151 (+0.145 to +0.161) |

F-measure, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005, estimated velocities** | | | | | | |
| `full` | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.277 |
| `no_spread` | 0.715 | 0.691 | 0.618 | 0.509 | 0.353 | 0.291 |
| `no_fade` | 0.715 | 0.673 | 0.587 | 0.485 | 0.331 | 0.256 |
| `neither` | 0.715 | 0.682 | 0.610 | 0.508 | 0.350 | 0.279 |
| **0005, label velocities** | | | | | | |
| `full` | 0.715 | 0.687 | 0.613 | 0.524 | 0.387 | 0.328 |
| `no_spread` | 0.715 | 0.697 | 0.637 | 0.547 | 0.407 | 0.355 |
| `no_fade` | 0.715 | 0.677 | 0.598 | 0.513 | 0.373 | 0.296 |
| `neither` | 0.715 | 0.688 | 0.624 | 0.541 | 0.397 | 0.328 |
| **0017, estimated velocities** | | | | | | |
| `full` | 0.781 | 0.740 | 0.678 | 0.567 | 0.387 | 0.299 |
| `no_spread` | 0.781 | 0.745 | 0.684 | 0.557 | 0.328 | 0.232 |
| `no_fade` | 0.781 | 0.734 | 0.670 | 0.558 | 0.416 | 0.353 |
| `neither` | 0.781 | 0.740 | 0.679 | 0.569 | 0.401 | 0.320 |
| **0017, label velocities** | | | | | | |
| `full` | 0.781 | 0.742 | 0.722 | 0.622 | 0.517 | 0.429 |
| `no_spread` | 0.781 | 0.748 | 0.730 | 0.614 | 0.463 | 0.370 |
| `no_fade` | 0.781 | 0.736 | 0.715 | 0.626 | 0.562 | 0.500 |
| `neither` | 0.781 | 0.742 | 0.725 | 0.631 | 0.555 | 0.483 |

Precision / recall, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005, estimated velocities** | | | | | | |
| `full` | 0.558 / 0.994 | 0.522 / 0.984 | 0.452 / 0.894 | 0.369 / 0.746 | 0.249 / 0.528 | 0.203 / 0.436 |
| `no_spread` | 0.558 / 0.994 | 0.533 / 0.984 | 0.479 / 0.871 | 0.401 / 0.696 | 0.286 / 0.460 | 0.242 / 0.364 |
| `no_fade` | 0.558 / 0.994 | 0.510 / 0.988 | 0.430 / 0.925 | 0.346 / 0.811 | 0.225 / 0.626 | 0.170 / 0.522 |
| `neither` | 0.558 / 0.994 | 0.522 / 0.985 | 0.460 / 0.906 | 0.381 / 0.763 | 0.260 / 0.537 | 0.206 / 0.435 |
| **0005, label velocities** | | | | | | |
| `full` | 0.558 / 0.994 | 0.527 / 0.986 | 0.467 / 0.893 | 0.398 / 0.766 | 0.298 / 0.555 | 0.254 / 0.464 |
| `no_spread` | 0.558 / 0.994 | 0.539 / 0.984 | 0.500 / 0.877 | 0.441 / 0.718 | 0.352 / 0.483 | 0.319 / 0.401 |
| `no_fade` | 0.558 / 0.994 | 0.515 / 0.989 | 0.443 / 0.920 | 0.372 / 0.827 | 0.262 / 0.650 | 0.204 / 0.538 |
| `neither` | 0.558 / 0.994 | 0.527 / 0.988 | 0.476 / 0.905 | 0.413 / 0.784 | 0.308 / 0.560 | 0.255 / 0.458 |
| **0017, estimated velocities** | | | | | | |
| `full` | 0.643 / 0.996 | 0.611 / 0.938 | 0.594 / 0.790 | 0.517 / 0.627 | 0.397 / 0.377 | 0.342 / 0.265 |
| `no_spread` | 0.643 / 0.996 | 0.620 / 0.933 | 0.618 / 0.766 | 0.545 / 0.570 | 0.402 / 0.278 | 0.350 / 0.174 |
| `no_fade` | 0.643 / 0.996 | 0.600 / 0.943 | 0.567 / 0.818 | 0.469 / 0.689 | 0.352 / 0.510 | 0.299 / 0.433 |
| `neither` | 0.643 / 0.996 | 0.611 / 0.938 | 0.590 / 0.800 | 0.504 / 0.653 | 0.382 / 0.422 | 0.322 / 0.317 |
| **0017, label velocities** | | | | | | |
| `full` | 0.643 / 0.996 | 0.610 / 0.947 | 0.629 / 0.848 | 0.554 / 0.709 | 0.513 / 0.521 | 0.459 / 0.403 |
| `no_spread` | 0.643 / 0.996 | 0.620 / 0.944 | 0.654 / 0.826 | 0.581 / 0.652 | 0.530 / 0.411 | 0.482 / 0.300 |
| `no_fade` | 0.643 / 0.996 | 0.600 / 0.950 | 0.603 / 0.878 | 0.521 / 0.784 | 0.474 / 0.691 | 0.427 / 0.602 |
| `neither` | 0.643 / 0.996 | 0.610 / 0.947 | 0.627 / 0.861 | 0.550 / 0.739 | 0.515 / 0.601 | 0.471 / 0.495 |

False positives per seed (mean): blur / left behind / displaced by up to 0.5 m / up to 1 m / more:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005, estimated velocities** | | | | | | |
| `full` | 1639 / 294 / 331 / 35 / 3 | 1611 / 565 / 384 / 73 / 25 | 1497 / 355 / 956 / 354 / 61 | 1345 / 325 / 1288 / 715 / 191 | 1040 / 261 / 1457 / 1593 / 539 | 795 / 252 / 1468 / 2138 / 1025 |
| `no_spread` | 1639 / 294 / 331 / 35 / 3 | 1562 / 530 / 358 / 66 / 24 | 1348 / 312 / 831 / 276 / 48 | 1158 / 265 / 1056 / 519 / 147 | 764 / 200 / 1105 / 1102 / 341 | 520 / 172 / 1001 / 1440 / 629 |
| `no_fade` | 1639 / 294 / 331 / 35 / 3 | 1699 / 587 / 408 / 77 / 25 | 1727 / 389 / 1087 / 373 / 63 | 1681 / 381 / 1588 / 793 / 204 | 1555 / 356 / 2104 / 2011 / 602 | 1476 / 401 / 2371 / 2973 / 1214 |
| `neither` | 1639 / 294 / 331 / 35 / 3 | 1637 / 552 / 377 / 68 / 24 | 1569 / 340 / 910 / 293 / 51 | 1443 / 306 / 1273 / 569 / 156 | 1175 / 252 / 1514 / 1377 / 371 | 980 / 265 / 1577 / 2000 / 732 |
| **0005, label velocities** | | | | | | |
| `full` | 1639 / 294 / 331 / 35 / 3 | 1632 / 506 / 385 / 70 / 15 | 1556 / 295 / 906 / 252 / 22 | 1470 / 285 / 1241 / 468 / 36 | 1084 / 279 / 1406 / 1134 / 109 | 872 / 302 / 1330 / 1654 / 354 |
| `no_spread` | 1639 / 294 / 331 / 35 / 3 | 1574 / 472 / 354 / 63 / 14 | 1410 / 250 / 753 / 180 / 19 | 1248 / 223 / 962 / 290 / 28 | 786 / 208 / 994 / 687 / 52 | 573 / 212 / 862 / 999 / 189 |
| `no_fade` | 1639 / 294 / 331 / 35 / 3 | 1725 / 524 / 407 / 72 / 15 | 1780 / 328 / 1040 / 273 / 23 | 1788 / 347 / 1523 / 531 / 36 | 1524 / 460 / 1960 / 1549 / 124 | 1460 / 619 / 2015 / 2362 / 488 |
| `neither` | 1639 / 294 / 331 / 35 / 3 | 1660 / 493 / 375 / 65 / 14 | 1614 / 279 / 859 / 192 / 20 | 1564 / 276 / 1184 / 326 / 28 | 1161 / 322 / 1388 / 926 / 59 | 983 / 403 / 1314 / 1473 / 248 |
| **0017, estimated velocities** | | | | | | |
| `full` | 756 / 165 / 168 / 20 / 8 | 709 / 322 / 175 / 39 / 16 | 523 / 391 / 236 / 76 / 51 | 410 / 257 / 302 / 194 / 191 | 208 / 163 / 193 / 240 / 439 | 163 / 121 / 154 / 221 / 491 |
| `no_spread` | 756 / 165 / 168 / 20 / 8 | 687 / 309 / 162 / 36 / 15 | 466 / 355 / 192 / 65 / 45 | 344 / 229 / 232 / 151 / 143 | 149 / 154 / 131 / 161 / 301 | 106 / 117 / 87 / 130 / 289 |
| `no_fade` | 756 / 165 / 168 / 20 / 8 | 738 / 340 / 190 / 42 / 17 | 595 / 437 / 292 / 94 / 62 | 535 / 312 / 417 / 276 / 260 | 331 / 181 / 340 / 405 / 782 | 277 / 144 / 309 / 439 / 1127 |
| `neither` | 756 / 165 / 168 / 20 / 8 | 715 / 320 / 175 / 38 / 16 | 543 / 397 / 241 / 79 / 54 | 451 / 275 / 327 / 223 / 211 | 245 / 167 / 234 / 288 / 549 | 203 / 129 / 199 / 290 / 688 |
| **0017, label velocities** | | | | | | |
| `full` | 756 / 165 / 168 / 20 / 8 | 752 / 293 / 186 / 29 / 20 | 587 / 302 / 228 / 34 / 30 | 524 / 321 / 289 / 99 / 90 | 313 / 345 / 205 / 103 / 110 | 292 / 329 / 184 / 140 / 128 |
| `no_spread` | 756 / 165 / 168 / 20 / 8 | 730 / 276 / 172 / 26 / 20 | 517 / 278 / 191 / 26 / 24 | 431 / 289 / 223 / 77 / 66 | 220 / 299 / 134 / 65 / 74 | 204 / 261 / 112 / 76 / 76 |
| `no_fade` | 756 / 165 / 168 / 20 / 8 | 782 / 303 / 201 / 30 / 21 | 671 / 328 / 285 / 45 / 37 | 661 / 349 / 408 / 136 / 111 | 513 / 403 / 376 / 213 / 164 | 467 / 436 / 378 / 309 / 239 |
| `neither` | 756 / 165 / 168 / 20 / 8 | 761 / 289 / 185 / 27 / 20 | 612 / 302 / 235 / 36 / 28 | 572 / 320 / 313 / 110 / 82 | 389 / 345 / 254 / 137 / 106 | 354 / 335 / 246 / 192 / 129 |

The scripts were one-off and are not in the repository.

## Where does the displaced occupancy come from?

A diagnosis, not a change of the method. **The protocol below was written before any of
these scores were computed**; only the labels had been looked at. Data and scoring are
those of the [two previous sections](#why-predictions-get-worse-with-the-horizon): drives
0005 and 0017, seeds 0 to 2, near moving objects. 0018 and 0060 are left out again.

**Questions:** which objects cause the displaced false positives (more than 0.25 m from
every actual return and every training return)? And how much of the decline disappears if
the objects move correctly?

**Source.** For every false positive, the positive contributions (weight times kernel) are
summed per track, and the track with the largest sum is the source. All free-space hinges
together count as one track. Tracks are grouped at the last training scan:

| Source | Definition |
|---|---|
| labelled | at least half of the hinges in the box of a moving label, grown by 0.1 m |
| mixed | some hinges in such a box, but fewer than half |
| other, moving | none in a box, estimated speed at least 0.5 m/s |
| other, resting | none in a box, estimated speed below 0.5 m/s |
| free space | hinges without a motion model |

Each group is also divided by whether the track was observed again in the last scan.

**Motion.** All settings use the same trained map; `P` and the weights evolve as in `full`:

| Name | Labelled objects | All others |
|---|---|---|
| `full` | estimated velocity | estimated velocity |
| `label` | constant label velocity | at rest |
| `rest_stop` | estimated velocity | at rest |
| `path` | path of the label | estimated velocity |
| `path_stop` | path of the label | at rest |
| `path_no_turn` | path of the label, but centers only translated as in Eq. (13) | at rest |

A label path is the planar position and heading of the box; `path` and `path_stop` also turn
the cluster centers. A label that ends early is continued with its last velocity. All
settings but `full` and `rest_stop` move objects by their labels, and `rest_stop` uses the
labels to choose which objects to stop, so only `full` is a result of the method.

Criteria:

- A source is called the main source if it causes at least half of the displaced false
  positives of `full` at `t* = 10` on both drives, with counts summed over the seeds.
- With `D = F(0) - F(10)` from means over the seeds, motion explains the share
  `1 - D(path_stop) / D(full)`. It is a main cause if this is at least 0.5 on both drives, and
  a minor one if it is below 0.2 on both. Otherwise the drives are described separately. The
  thresholds are arbitrary choices.
- `rest_stop` and `path` separate the two kinds of objects, and `path_stop` against
  `path_no_turn` shows the effect of Eq. (13).
- The results are only used if the counts of `full` and `label` are identical to those of the
  previous section, all settings agree at `t* = 0`, and the sources add up to the total.

Labels, from a check without scores: summed over the runs, 39 moving objects are labelled
at `t* = 0` in 0005 and 16 in 0017, of which 2 and 5 lose their label before `t* = 10`.
Another 2 and 6 are labelled only later, so correct motion cannot help there. Over ten
scans the median turn is 9.5 degrees for the cyclist, 4.7 for the van, and 1.3 for cars.

### Results of the source analysis

All 90 runs finished. `full` and `label` have exactly the counts of the previous section, all
settings agree at `t* = 0`, and the sources add up.

**The labelled moving objects are the main source** of the displaced false positives: 84 %
in 0005 and 64 % in 0017 at `t* = 10`. This has to be read with the scoring area in mind,
which only covers the surroundings of these objects.

**Motion explains 0.616 of the decline in 0005 and 0.485 in 0017.** The second value is just
below the threshold of 0.5, so by the criterion above motion is a main cause in 0005 but not
on both drives.

- With the label paths, the F-measure at `t* = 10` nearly doubles, from 0.277 to 0.547 and
  from 0.299 to 0.533. This uses the true future positions and is no result of the method.
- **A constant label velocity recovers much less** (0.118 and 0.271). It is the difference
  of the last two label positions, so this can be due to real changes of speed and heading
  as well as to noise in that difference. The two were not separated.
- The motion of all other objects hardly matters here: stopping them explains 0.022 and
  -0.026. In 0017 it removes a quarter of the displaced false positives, but more are
  left behind instead and recall is lost.
- **Eq. (13) hardly matters.** Not turning the cluster centers changes the F-measure at
  `t* = 10` by -0.006 in 0005 and +0.003 in 0017.
- About 13 % of the displaced false positives come from tracks that were not observed again
  in the last scan, on both drives. Old tracks are thus not the main problem.
- Even on the label paths, the labelled objects cause about 5 times as many displaced false
  positives at `t* = 10` as at 0 in 0005. Why is not known. Part of the decline therefore
  remains without motion errors: 0.168 and 0.248.

Displaced false positives at `t* = 10` by source, summed over seeds. In brackets, those of
tracks that were not observed again in the last training scan:

| Source | 0005, `full` | 0005, `path_stop` | 0017, `full` | 0017, `path_stop` |
|---|---|---|---|---|
| labelled | 0.841: 11685 (1430) | 0.834: 4642 (447) | 0.643: 1669 (245) | 0.710: 645 (26) |
| mixed | 0.020: 284 (0) | 0.038: 214 (0) | 0.016: 41 (41) | 0.019: 17 (17) |
| other, moving | 0.103: 1432 (333) | 0.046: 255 (107) | 0.336: 871 (47) | 0.256: 233 (61) |
| other, resting | 0.032: 440 (63) | 0.073: 405 (26) | 0.001: 3 (2) | 0.002: 2 (2) |
| free space | 0.004: 54 | 0.010: 53 | 0.005: 12 | 0.013: 12 |

Motion, with shares of the decline from means over the seeds (range of the seeds):

| | 0005, decline | 0005, share explained | 0017, decline | 0017, share explained |
|---|---|---|---|---|
| `full` | 0.438 | - | 0.483 | - |
| `label` | 0.386 | +0.118 (+0.111 to +0.122) | 0.352 | +0.271 (+0.239 to +0.298) |
| `rest_stop` | 0.428 | +0.022 (+0.017 to +0.025) | 0.495 | -0.026 (-0.045 to -0.016) |
| `path` | 0.186 | +0.575 (+0.568 to +0.581) | 0.242 | +0.499 (+0.488 to +0.515) |
| `path_stop` | 0.168 | +0.616 (+0.608 to +0.626) | 0.248 | +0.485 (+0.467 to +0.506) |
| `path_no_turn` | 0.173 | +0.604 (+0.592 to +0.613) | 0.246 | +0.491 (+0.473 to +0.510) |

F-measure, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| `full` | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.277 |
| `label` | 0.715 | 0.687 | 0.613 | 0.524 | 0.387 | 0.328 |
| `rest_stop` | 0.715 | 0.684 | 0.603 | 0.496 | 0.347 | 0.286 |
| `path` | 0.715 | 0.687 | 0.634 | 0.597 | 0.549 | 0.529 |
| `path_stop` | 0.715 | 0.690 | 0.637 | 0.600 | 0.562 | 0.547 |
| `path_no_turn` | 0.715 | 0.690 | 0.636 | 0.597 | 0.559 | 0.541 |
| **0017** | | | | | | |
| `full` | 0.781 | 0.740 | 0.678 | 0.567 | 0.387 | 0.299 |
| `label` | 0.781 | 0.742 | 0.722 | 0.622 | 0.517 | 0.429 |
| `rest_stop` | 0.781 | 0.732 | 0.673 | 0.554 | 0.378 | 0.286 |
| `path` | 0.781 | 0.754 | 0.746 | 0.677 | 0.604 | 0.539 |
| `path_stop` | 0.781 | 0.747 | 0.742 | 0.665 | 0.600 | 0.533 |
| `path_no_turn` | 0.781 | 0.747 | 0.741 | 0.666 | 0.596 | 0.536 |

Precision / recall, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| `full` | 0.558 / 0.994 | 0.522 / 0.984 | 0.452 / 0.894 | 0.369 / 0.746 | 0.249 / 0.528 | 0.203 / 0.436 |
| `label` | 0.558 / 0.994 | 0.527 / 0.986 | 0.467 / 0.893 | 0.398 / 0.766 | 0.298 / 0.555 | 0.254 / 0.464 |
| `rest_stop` | 0.558 / 0.994 | 0.524 / 0.984 | 0.455 / 0.891 | 0.372 / 0.744 | 0.257 / 0.531 | 0.212 / 0.440 |
| `path` | 0.558 / 0.994 | 0.526 / 0.989 | 0.477 / 0.945 | 0.448 / 0.893 | 0.410 / 0.830 | 0.403 / 0.769 |
| `path_stop` | 0.558 / 0.994 | 0.529 / 0.989 | 0.481 / 0.942 | 0.453 / 0.891 | 0.424 / 0.833 | 0.423 / 0.773 |
| `path_no_turn` | 0.558 / 0.994 | 0.530 / 0.988 | 0.482 / 0.935 | 0.452 / 0.879 | 0.424 / 0.819 | 0.420 / 0.762 |
| **0017** | | | | | | |
| `full` | 0.643 / 0.996 | 0.611 / 0.938 | 0.594 / 0.790 | 0.517 / 0.627 | 0.397 / 0.377 | 0.342 / 0.265 |
| `label` | 0.643 / 0.996 | 0.610 / 0.947 | 0.629 / 0.848 | 0.554 / 0.709 | 0.513 / 0.521 | 0.459 / 0.403 |
| `rest_stop` | 0.643 / 0.996 | 0.607 / 0.924 | 0.595 / 0.775 | 0.506 / 0.610 | 0.395 / 0.363 | 0.338 / 0.248 |
| `path` | 0.643 / 0.996 | 0.618 / 0.967 | 0.639 / 0.894 | 0.595 / 0.787 | 0.556 / 0.661 | 0.535 / 0.544 |
| `path_stop` | 0.643 / 0.996 | 0.614 / 0.953 | 0.641 / 0.879 | 0.585 / 0.770 | 0.559 / 0.647 | 0.539 / 0.527 |
| `path_no_turn` | 0.643 / 0.996 | 0.614 / 0.953 | 0.641 / 0.878 | 0.585 / 0.773 | 0.555 / 0.645 | 0.540 / 0.531 |

False positives per seed (mean), blur / left behind / displaced:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| `full` | 1639 / 294 / 369 | 1611 / 565 / 482 | 1497 / 355 / 1371 | 1345 / 325 / 2193 | 1040 / 261 / 3589 | 795 / 252 / 4632 |
| `label` | 1639 / 294 / 369 | 1632 / 506 / 470 | 1556 / 295 / 1180 | 1470 / 285 / 1745 | 1084 / 279 / 2649 | 872 / 302 / 3337 |
| `rest_stop` | 1639 / 294 / 369 | 1612 / 552 / 465 | 1508 / 353 / 1310 | 1400 / 363 / 2039 | 1073 / 347 / 3276 | 851 / 356 / 4201 |
| `path` | 1639 / 294 / 369 | 1638 / 507 / 475 | 1631 / 290 / 1157 | 1567 / 241 / 1523 | 1391 / 190 / 2076 | 1292 / 189 / 2293 |
| `path_stop` | 1639 / 294 / 369 | 1639 / 494 / 458 | 1642 / 286 / 1094 | 1621 / 277 / 1366 | 1424 / 276 / 1762 | 1349 / 291 / 1856 |
| `path_no_turn` | 1639 / 294 / 369 | 1623 / 499 / 460 | 1602 / 293 / 1096 | 1585 / 279 / 1360 | 1369 / 275 / 1765 | 1291 / 291 / 1907 |
| **0017** | | | | | | |
| `full` | 756 / 165 / 197 | 709 / 322 / 231 | 523 / 391 / 363 | 410 / 257 / 687 | 208 / 163 / 872 | 163 / 121 / 865 |
| `label` | 756 / 165 / 197 | 752 / 293 / 235 | 587 / 302 / 293 | 524 / 321 / 477 | 313 / 345 / 418 | 292 / 329 / 453 |
| `rest_stop` | 756 / 165 / 197 | 698 / 343 / 226 | 508 / 416 / 324 | 398 / 379 / 598 | 202 / 339 / 664 | 156 / 299 / 645 |
| `path` | 756 / 165 / 197 | 768 / 272 / 222 | 645 / 255 / 293 | 588 / 200 / 452 | 436 / 164 / 548 | 391 / 154 / 524 |
| `path_stop` | 756 / 165 / 197 | 757 / 292 / 218 | 630 / 281 / 254 | 577 / 321 / 364 | 430 / 340 / 341 | 384 / 332 / 303 |
| `path_no_turn` | 756 / 165 / 197 | 758 / 291 / 218 | 630 / 282 / 253 | 582 / 321 / 366 | 435 / 340 / 350 | 378 / 336 / 307 |

Displaced false positives of `full` by source and horizon, summed over seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| labelled | 946 | 1188 | 3653 | 5709 | 9243 | 11685 |
| mixed | 4 | 17 | 41 | 62 | 122 | 284 |
| other, moving | 79 | 159 | 292 | 622 | 1073 | 1432 |
| other, resting | 77 | 80 | 117 | 174 | 296 | 440 |
| free space | 0 | 2 | 9 | 13 | 33 | 54 |
| **0017** | | | | | | |
| labelled | 486 | 585 | 877 | 1522 | 1695 | 1669 |
| mixed | 7 | 12 | 7 | 60 | 58 | 41 |
| other, moving | 96 | 89 | 200 | 458 | 836 | 871 |
| other, resting | 0 | 0 | 0 | 6 | 4 | 3 |
| free space | 1 | 7 | 6 | 14 | 23 | 12 |

The scripts were one-off and are not in the repository.

## Why does a constant label velocity fall short of the label path?

A diagnosis, not a change of the method. **The protocol below was written before any of
these scores were computed.** Data and scoring are those of the
[previous sections](#why-predictions-get-worse-with-the-horizon): drives 0005 and 0017,
seeds 0 to 2, near moving objects. 0018 and 0060 are left out again.

**Question:** is the velocity at `t* = 0` measured badly (noise), or do speed and heading
really change afterwards?

Only the labelled objects are moved, as follows; all others are at rest. `P` and the
weights evolve as in `full`.

| Name | Motion of labelled objects | Labels used |
|---|---|---|
| `label` | constant velocity from the last two labels, as before | past |
| `label_5` | constant velocity from a line fitted to the five training scans | past |
| `smooth` | constant velocity at `t* = 0` from a quadratic fit to 4 scans before and after | past and future |
| `smooth_turn` | as `smooth`, turning at the fitted rate with constant speed | past and future |
| `smooth_acc` | as `smooth`, plus the acceleration of the same fit | past and future |
| `path_stop` | path of the label, as before | past and future |

- `full` and `rest_stop` (estimated velocity, others at rest) are repeated for comparison.
- The new settings move and turn the cluster centers about the label box, as `path_stop`
  does. Headings come from the same fits.
- Fits use the labels that exist. If only one label of the past exists, the next one is
  used as well, as for `label`.

Criteria:

- With `D = F(0) - F(10)` from means over the seeds, the gap is
  `G = D(label) - D(path_stop)`. The share of noise is `(D(label) - D(smooth)) / G`, and that
  of real changes `(D(smooth) - D(path_stop)) / G`; they add up to 1.
- The one with at least 0.5 on both drives is called the main reason. If the drives differ,
  they are described separately. The threshold is an arbitrary choice.
- What `smooth_turn` and `smooth_acc` recover of the real changes is given as a share of `G`.
- Past labels alone are only said to help if `label_5` has a smaller decline than `label` on
  both drives and for every seed.
- The results are only used if `full`, `label`, `rest_stop`, and `path_stop` have exactly the
  counts of the previous section and all settings agree at `t* = 0`.

`smooth` is an estimate too, and it sees four future scans, so the share of noise may come out
too large. The labels are drawn by people and have errors of their own.

Position error after 10 scans, from a check on the labels alone without a map or scores
(median in m, objects labelled until then):

| | `label` | `label_5` | `smooth` | `smooth_turn` | `smooth_acc` |
|---|---|---|---|---|---|
| 0005, van (18 cases) | 0.64 | 0.58 | 0.36 | 0.26 | 0.30 |
| 0005, cyclist (18) | 0.56 | 0.71 | 0.56 | 0.31 | 0.18 |
| 0017, cars (11) | 0.50 | 0.29 | 0.19 | 0.25 | 0.21 |

### Results of the velocity analysis

All 90 runs finished. The four repeated settings have exactly the counts of the previous
section, and all settings agree at `t* = 0`.

**The two drives differ, so there is no common main reason.** In 0005, 0.914 of the gap is due
to real changes of motion after `t* = 0`. In 0017, noise in the label velocity has the larger
share, but only just (0.528 against 0.472).

- **In 0005 the constant velocity itself is the limit.** Even with the smoothed velocity,
  the F-measure at `t* = 10` is 0.347, against 0.547 on the label path. The turn or the
  acceleration recovers 0.468 or 0.593 of the gap. The two overlap, since a turn is also an
  acceleration, so they must not be added.
- In 0017 neither helps clearly (0.057 and -0.045). The cars drive almost straight.
- **Five past labels do not help on both drives.** `label_5` is better than `label` in 0017 and
  worse in 0005, for every seed. Averaging over the past reduces noise, but lags behind when
  the motion changes.
- Not planned in the protocol: going from the velocities estimated by the method
  (`rest_stop`) to the smoothed label velocity recovers 0.23 of the difference to the label
  path at `t* = 10` in 0005, but 0.80 in 0017. Better velocity estimates could thus help the
  cars of 0017 most, while 0005 would also need a motion model that is not in the paper.
- `smooth`, `smooth_turn`, and `smooth_acc` see future labels. Their scores are diagnoses,
  not something a method could reach with past data. The results rest on one van and one
  cyclist in 0005 and a few cars in 0017.

Shares of the gap `G`, from means over the seeds (range of the seeds):

| | 0005 | 0017 |
|---|---|---|
| Gap `G` | 0.218 | 0.104 |
| **Noise**: `label` to `smooth` | 0.086 (0.081 to 0.093) | 0.528 (0.507 to 0.554) |
| **Real changes**: `smooth` to `path_stop` | 0.914 (0.907 to 0.919) | 0.472 (0.446 to 0.493) |
| Turning: `smooth` to `smooth_turn` | 0.468 (0.460 to 0.475) | 0.057 (0.034 to 0.099) |
| Acceleration: `smooth` to `smooth_acc` | 0.593 (0.584 to 0.601) | -0.045 (-0.073 to -0.008) |
| Five past labels: `label` to `label_5` | -0.125 (-0.131 to -0.120) | 0.160 (0.147 to 0.177) |

F-measure, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| `full` | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.277 |
| `rest_stop` | 0.715 | 0.684 | 0.603 | 0.496 | 0.347 | 0.286 |
| `label` | 0.715 | 0.687 | 0.613 | 0.524 | 0.387 | 0.328 |
| `label_5` | 0.715 | 0.687 | 0.612 | 0.503 | 0.354 | 0.301 |
| `smooth` | 0.715 | 0.687 | 0.633 | 0.563 | 0.418 | 0.347 |
| `smooth_turn` | 0.715 | 0.687 | 0.633 | 0.590 | 0.517 | 0.449 |
| `smooth_acc` | 0.715 | 0.687 | 0.634 | 0.592 | 0.528 | 0.476 |
| `path_stop` | 0.715 | 0.690 | 0.637 | 0.600 | 0.562 | 0.547 |
| **0017** | | | | | | |
| `full` | 0.781 | 0.740 | 0.678 | 0.567 | 0.387 | 0.299 |
| `rest_stop` | 0.781 | 0.732 | 0.673 | 0.554 | 0.378 | 0.286 |
| `label` | 0.781 | 0.742 | 0.722 | 0.622 | 0.517 | 0.429 |
| `label_5` | 0.781 | 0.745 | 0.736 | 0.654 | 0.534 | 0.446 |
| `smooth` | 0.781 | 0.745 | 0.744 | 0.666 | 0.576 | 0.484 |
| `smooth_turn` | 0.781 | 0.745 | 0.743 | 0.668 | 0.596 | 0.490 |
| `smooth_acc` | 0.781 | 0.744 | 0.742 | 0.668 | 0.570 | 0.479 |
| `path_stop` | 0.781 | 0.747 | 0.742 | 0.665 | 0.600 | 0.533 |

Precision / recall, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| `full` | 0.558 / 0.994 | 0.522 / 0.984 | 0.452 / 0.894 | 0.369 / 0.746 | 0.249 / 0.528 | 0.203 / 0.436 |
| `rest_stop` | 0.558 / 0.994 | 0.524 / 0.984 | 0.455 / 0.891 | 0.372 / 0.744 | 0.257 / 0.531 | 0.212 / 0.440 |
| `label` | 0.558 / 0.994 | 0.527 / 0.986 | 0.467 / 0.893 | 0.398 / 0.766 | 0.298 / 0.555 | 0.254 / 0.464 |
| `label_5` | 0.558 / 0.994 | 0.527 / 0.988 | 0.465 / 0.894 | 0.383 / 0.732 | 0.269 / 0.517 | 0.230 / 0.433 |
| `smooth` | 0.558 / 0.994 | 0.527 / 0.988 | 0.479 / 0.931 | 0.426 / 0.831 | 0.318 / 0.612 | 0.266 / 0.499 |
| `smooth_turn` | 0.558 / 0.994 | 0.526 / 0.988 | 0.478 / 0.937 | 0.443 / 0.881 | 0.390 / 0.766 | 0.345 / 0.642 |
| `smooth_acc` | 0.558 / 0.994 | 0.526 / 0.988 | 0.480 / 0.937 | 0.447 / 0.878 | 0.398 / 0.783 | 0.366 / 0.683 |
| `path_stop` | 0.558 / 0.994 | 0.529 / 0.989 | 0.481 / 0.942 | 0.453 / 0.891 | 0.424 / 0.833 | 0.423 / 0.773 |
| **0017** | | | | | | |
| `full` | 0.643 / 0.996 | 0.611 / 0.938 | 0.594 / 0.790 | 0.517 / 0.627 | 0.397 / 0.377 | 0.342 / 0.265 |
| `rest_stop` | 0.643 / 0.996 | 0.607 / 0.924 | 0.595 / 0.775 | 0.506 / 0.610 | 0.395 / 0.363 | 0.338 / 0.248 |
| `label` | 0.643 / 0.996 | 0.610 / 0.947 | 0.629 / 0.848 | 0.554 / 0.709 | 0.513 / 0.521 | 0.459 / 0.403 |
| `label_5` | 0.643 / 0.996 | 0.613 / 0.950 | 0.640 / 0.867 | 0.581 / 0.749 | 0.529 / 0.539 | 0.488 / 0.411 |
| `smooth` | 0.643 / 0.996 | 0.612 / 0.950 | 0.645 / 0.878 | 0.588 / 0.769 | 0.554 / 0.601 | 0.516 / 0.456 |
| `smooth_turn` | 0.643 / 0.996 | 0.612 / 0.950 | 0.644 / 0.878 | 0.587 / 0.776 | 0.558 / 0.638 | 0.505 / 0.476 |
| `smooth_acc` | 0.643 / 0.996 | 0.612 / 0.950 | 0.642 / 0.879 | 0.588 / 0.774 | 0.538 / 0.606 | 0.507 / 0.454 |
| `path_stop` | 0.643 / 0.996 | 0.614 / 0.953 | 0.641 / 0.879 | 0.585 / 0.770 | 0.559 / 0.647 | 0.539 / 0.527 |

False positives per seed (mean), blur / left behind / displaced:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| `full` | 1639 / 294 / 369 | 1611 / 565 / 482 | 1497 / 355 / 1371 | 1345 / 325 / 2193 | 1040 / 261 / 3589 | 795 / 252 / 4632 |
| `rest_stop` | 1639 / 294 / 369 | 1612 / 552 / 465 | 1508 / 353 / 1310 | 1400 / 363 / 2039 | 1073 / 347 / 3276 | 851 / 356 / 4201 |
| `label` | 1639 / 294 / 369 | 1632 / 506 / 470 | 1556 / 295 / 1180 | 1470 / 285 / 1745 | 1084 / 279 / 2649 | 872 / 302 / 3337 |
| `label_5` | 1639 / 294 / 369 | 1631 / 517 / 464 | 1541 / 279 / 1233 | 1411 / 266 / 1898 | 1028 / 263 / 3011 | 832 / 308 / 3647 |
| `smooth` | 1639 / 294 / 369 | 1648 / 506 / 460 | 1584 / 284 / 1140 | 1505 / 271 / 1620 | 1174 / 269 / 2578 | 978 / 303 / 3273 |
| `smooth_turn` | 1639 / 294 / 369 | 1650 / 506 / 461 | 1644 / 292 / 1102 | 1635 / 279 / 1441 | 1361 / 274 / 2034 | 1236 / 291 / 2506 |
| `smooth_acc` | 1639 / 294 / 369 | 1652 / 505 / 462 | 1639 / 291 / 1093 | 1609 / 280 / 1406 | 1397 / 291 / 1939 | 1275 / 298 / 2349 |
| `path_stop` | 1639 / 294 / 369 | 1639 / 494 / 458 | 1642 / 286 / 1094 | 1621 / 277 / 1366 | 1424 / 276 / 1762 | 1349 / 291 / 1856 |
| **0017** | | | | | | |
| `full` | 756 / 165 / 197 | 709 / 322 / 231 | 523 / 391 / 363 | 410 / 257 / 687 | 208 / 163 / 872 | 163 / 121 / 865 |
| `rest_stop` | 756 / 165 / 197 | 698 / 343 / 226 | 508 / 416 / 324 | 398 / 379 / 598 | 202 / 339 / 664 | 156 / 299 / 645 |
| `label` | 756 / 165 / 197 | 752 / 293 / 235 | 587 / 302 / 293 | 524 / 321 / 477 | 313 / 345 / 418 | 292 / 329 / 453 |
| `label_5` | 756 / 165 / 197 | 747 / 297 / 224 | 604 / 292 / 259 | 536 / 321 / 393 | 329 / 341 / 372 | 300 / 318 / 359 |
| `smooth` | 756 / 165 / 197 | 757 / 293 / 222 | 610 / 284 / 248 | 564 / 321 / 363 | 372 / 338 / 342 | 320 / 316 / 332 |
| `smooth_turn` | 756 / 165 / 197 | 757 / 293 / 223 | 614 / 285 / 248 | 581 / 321 / 363 | 397 / 339 / 364 | 328 / 328 / 399 |
| `smooth_acc` | 756 / 165 / 197 | 758 / 294 / 223 | 620 / 282 / 255 | 587 / 321 / 346 | 409 / 343 / 381 | 306 / 338 / 355 |
| `path_stop` | 756 / 165 / 197 | 757 / 292 / 218 | 630 / 281 / 254 | 577 / 321 / 364 | 430 / 340 / 341 | 384 / 332 / 303 |

The scripts were one-off and are not in the repository.

## Where do the velocity errors of the method come from?

A diagnosis, not a change of the method. **The protocol below was written before any of
these errors were computed.** It uses drives 0005 (18 runs) and 0017 (12 runs) with the
options on, and seeds 0 to 2. No occupancy is scored. 0018 and 0060 are left out again.

**Question:** which stage makes the estimated velocity of a labelled moving object wrong at
the last training scan: segmentation and matching, alignment (ICP), or the Kalman filter?

The reference is the velocity `smooth` of the
[previous section](#why-does-a-constant-label-velocity-fall-short-of-the-label-path). The
error is the length of the difference of the planar velocities in m/s. Correct values are
put in stage by stage, always with the ICP and the filter of the method:

| Name | Clusters and matching | Motion between scans | Filter |
|---|---|---|---|
| `method` | of the method | ICP | unchanged |
| `label_match` | occupied clusters in the label box, grown by 0.1 m | ICP | unchanged |
| `label_motion` | - | from the smooth label path | unchanged |
| `label_motion_warm` | - | from the smooth label path | starts at the first measurement |

- Every object labelled at `t* = 0` counts once per run: 39 in 0005 and 16 in 0017 per seed.
- `method` takes the velocity of the segment with the most clusters in the box in the last
  scan. Objects without such a segment, or without any pair of scans to measure, are counted
  separately and left out of all four.
- Pairs of scans without a label or without clusters in the box give no measurement, and the
  filter only predicts. The filter starts at the first scan with clusters in the box.

With `E` the mean error over the objects, averaged over seeds, the shares are:

- Segmentation and matching: `E(method) - E(label_match)`
- Alignment, including changes of the visible surface: `E(label_match) - E(label_motion)`
- Start of the filter at rest: `E(label_motion) - E(label_motion_warm)`
- Lag of the filter: `E(label_motion_warm)`

Criteria:

- A stage with at least 0.5 of `E(method)` on both drives is called the main reason. Otherwise
  the drives are described separately. The threshold is an arbitrary choice.
- Medians and the share of objects above 1 m/s are given as well, since a few large errors can
  dominate the mean. If they lead to another conclusion, this is stated.
- Errors are also given by class, by the number of measurements, and as signed means along
  and across the direction of motion.
- The results are only used if applying the filter to the recorded measurements gives
  exactly the velocities stored in the map, and if the shares add up to `E(method)`.

Known from the filter equations alone: objects start at rest, so with exact measurements the
filter reaches only 50 %, 80 %, 92.3 %, and 97.1 % of the true velocity after 1 to 4 of them. The
values are the same with the noise of the paper. Five scans give four measurements.

The reference is an estimate that uses four future labels, and the box may contain clusters
of nearby structure. There are few objects, and the same ones appear in several runs.

### Results of the velocity errors

All 90 runs finished. Replaying the filter gives exactly the velocities in the map, and the
shares add up. All 165 objects (39 and 16 per seed) had a velocity and at least one
measurement.

**No stage reaches half of the error on both drives, so there is no common main reason.** In
0017 the largest share is the start of the filter at rest (0.480), in 0005 segmentation and
matching (0.381).

- **The estimated speeds are too low.** The mean error along the direction of motion is
  negative for every class on both drives, for example -0.64 m/s for the cars in 0017.
- **The start at rest costs more than expected from the equations alone** in 0017: 0.43 m/s,
  against 0.32 m/s for four exact measurements at 10.8 m/s. One car has only three pairs
  of scans with a label.
- **In 0005 the segmentation share comes from tracks that were lost.** In 11 of 117 cases the
  track had received only one or two measurements, all for the van in four of the runs. They
  make up 90 % of that share.
  A new track starts at rest again, so its velocity is far too low. Without such cases,
  `method` and `label_match` are almost equal (0.33 and 0.31 m/s). This was not planned in the
  protocol.
- The median leads to another conclusion in 0005: there the lag is the largest part (0.11 of
  0.28 m/s), and segmentation is small. In 0017 the start at rest remains the largest part.
- With exact motion and a filter that does not start at rest, 0.11 and 0.09 m/s remain.

The start at rest thus acts on both drives: directly in 0017, and through lost tracks in
0005. How much a better start would improve the occupancy predictions was not tested.

Shares of the mean error (range of the seeds):

| | 0005, m/s | 0005, share | 0017, m/s | 0017, share |
|---|---|---|---|---|
| `E(method)` | 0.49 | 1 | 0.89 | 1 |
| Segmentation and matching | 0.19 | 0.381 (0.334 to 0.413) | 0.18 | 0.199 (0.186 to 0.208) |
| Alignment | 0.11 | 0.230 (0.203 to 0.256) | 0.20 | 0.224 (0.193 to 0.260) |
| Start at rest | 0.08 | 0.163 (0.157 to 0.172) | 0.43 | 0.480 (0.447 to 0.498) |
| Lag | 0.11 | 0.225 (0.217 to 0.238) | 0.09 | 0.097 (0.090 to 0.101) |

Error in m/s, mean / median / share above 1 m/s, means over seeds:

| | 0005 | 0017 |
|---|---|---|
| `method` | 0.49 / 0.28 / 0.10 | 0.89 / 0.65 / 0.25 |
| `label_match` | 0.30 / 0.25 / 0.01 | 0.72 / 0.55 / 0.21 |
| `label_motion` | 0.19 / 0.18 / 0.00 | 0.52 / 0.38 / 0.12 |
| `label_motion_warm` | 0.11 / 0.11 / 0.00 | 0.09 / 0.07 / 0.00 |

By class, all seeds; mean / median error (signed mean along, across):

| | Cases | Speed | `method` | `label_match` | `label_motion` | `label_motion_warm` |
|---|---|---|---|---|---|---|
| 0005, Car | 3 | 3.1 | 0.56 / 0.58 (-0.33, -0.45) | 0.42 / 0.44 (-0.22, -0.35) | 0.07 / 0.07 (-0.07, -0.01) | 0.20 / 0.20 (+0.20, -0.02) |
| 0005, Cyclist | 54 | 4.8 | 0.23 / 0.22 (-0.11, -0.01) | 0.23 / 0.22 (-0.12, -0.01) | 0.17 / 0.18 (-0.14, -0.00) | 0.10 / 0.10 (-0.00, -0.00) |
| 0005, Pedestrian | 6 | 1.1 | 0.34 / 0.37 (-0.26, -0.07) | 0.16 / 0.14 (-0.07, -0.09) | 0.16 / 0.16 (-0.11, +0.04) | 0.07 / 0.07 (+0.00, +0.04) |
| 0005, Van | 54 | 6.0 | 0.76 / 0.54 (-0.60, +0.04) | 0.39 / 0.34 (-0.19, +0.08) | 0.22 / 0.18 (-0.19, -0.00) | 0.12 / 0.11 (-0.02, -0.00) |
| 0017, Car | 48 | 10.8 | 0.89 / 0.65 (-0.64, +0.09) | 0.72 / 0.55 (-0.56, +0.07) | 0.52 / 0.38 (-0.51, +0.02) | 0.09 / 0.07 (-0.06, +0.02) |

By number of measurements of the method, same columns:

| | Cases | Speed | `method` | `label_match` | `label_motion` | `label_motion_warm` |
|---|---|---|---|---|---|---|
| 0005, 1 | 3 | 7.6 | 3.60 / 3.62 (-3.59, -0.20) | 0.29 / 0.31 (+0.16, +0.24) | 0.17 / 0.17 (-0.13, -0.12) | 0.17 / 0.17 (+0.10, -0.13) |
| 0005, 2 | 8 | 7.4 | 1.39 / 1.36 (-1.37, -0.12) | 0.19 / 0.20 (-0.12, -0.04) | 0.27 / 0.32 (-0.26, -0.04) | 0.12 / 0.13 (-0.05, -0.04) |
| 0005, 4 | 106 | 4.9 | 0.33 / 0.27 (-0.18, +0.01) | 0.31 / 0.25 (-0.16, +0.02) | 0.18 / 0.17 (-0.16, +0.01) | 0.11 / 0.11 (-0.01, +0.01) |
| 0017, 4 | 48 | 10.8 | 0.89 / 0.65 (-0.64, +0.09) | 0.72 / 0.55 (-0.56, +0.07) | 0.52 / 0.38 (-0.51, +0.02) | 0.09 / 0.07 (-0.06, +0.02) |

The scripts were one-off and are not in the repository.

## Starting the filter at the first measured velocity

`initial_velocity: measured` ([description](deviations.md#start-of-the-filter-at-rest)) is not in
the paper and off by default. It was designed after the
[velocity errors](#where-do-the-velocity-errors-of-the-method-come-from) of drives 0005 and 0017
had been analysed. **The protocol below was written before any score with the option was
computed.**

`measured` is added to the five options of `full` ([settings](#effect-of-each-option)) and
compared with `full`. Intervals of the starting scans, seeds 0 to 2, and the two areas are the
same as before.

1. **Development** on 0005 and 0017. The option passes if both hold:
   - Near moving objects, the F-measure at `t* = 10` is higher than that of `full` on both
     drives and for all three seeds.
   - Over the whole scene, the mean F-measure at `t* = 10` over the seeds is at most 0.005
     lower than that of `full` on each drive. The tolerance is an arbitrary choice.
2. **Independent check** on 0018 and 0060, once, with the same criteria, and only if the option
   passes the first step. The option is not changed because of the outcome.

The velocity errors on 0005 and 0017 are measured again, and the synthetic scene is evaluated
for reference. Neither counts for the criteria. The main risk is that errors of the first
measurement pass on in full, which could increase the false motion of static structure.

As a check, the default must reproduce the earlier scores of `full` for 0017 and seed 0.

### Result: the option does not pass

**The option fails the development step, so 0018 and 0060 were not evaluated.** Near moving
objects it is better on both drives and for all seeds, but over the whole scene the mean loss
in 0017 is 0.0053, just above the tolerance of 0.005. The rounded tables could not settle this,
so the F-measures of 0017 were also computed without rounding; they agree with the tables. The
tolerance was not changed.

Difference of the F-measure at `t* = 10`, `measured` minus `full`, rounded:

| | Seed 0 | Seed 1 | Seed 2 | Mean | Criterion |
|---|---|---|---|---|---|
| 0005, near moving objects | +0.018 | +0.012 | +0.013 | +0.014 | met |
| 0017, near moving objects | +0.035 | +0.027 | +0.025 | +0.029 | met |
| 0005, whole scene | -0.001 | -0.003 | -0.003 | -0.002 | met |
| 0017, whole scene | -0.003 | -0.005 | -0.007 | -0.0053 | **not met** |

F-measure, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005, near moving objects** | | | | | | |
| `full` | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.277 |
| `measured` | 0.717 | 0.690 | 0.614 | 0.508 | 0.357 | 0.291 |
| **0017, near moving objects** | | | | | | |
| `full` | 0.781 | 0.740 | 0.678 | 0.567 | 0.387 | 0.299 |
| `measured` | 0.788 | 0.754 | 0.716 | 0.605 | 0.437 | 0.328 |
| **0005, whole scene** | | | | | | |
| HM | 0.762 | 0.752 | 0.724 | 0.700 | 0.655 | 0.621 |
| `full` | 0.809 | 0.803 | 0.777 | 0.745 | 0.696 | 0.659 |
| `measured` | 0.809 | 0.802 | 0.776 | 0.744 | 0.694 | 0.657 |
| **0017, whole scene** | | | | | | |
| HM | 0.681 | 0.660 | 0.606 | 0.583 | 0.571 | 0.566 |
| `full` | 0.743 | 0.741 | 0.725 | 0.699 | 0.642 | 0.604 |
| `measured` | 0.742 | 0.742 | 0.726 | 0.696 | 0.636 | 0.598 |

- The velocities of the labelled objects do improve: the mean error falls from 0.49 to
  0.30 m/s in 0005 and from 0.89 to 0.76 m/s in 0017, the median from 0.28 to 0.23 and from 0.65
  to 0.46 m/s.
- The loss over the whole scene fits the expected risk that errors of the first measurement
  move static structure. This was not examined.
- In the synthetic scene the F-measure changes by at most 0.006 at every `t*`, near moving
  objects and over the whole scene.
- The default reproduces the earlier tables of `full` for 0017 and seed 0 exactly.

The option stays in the code, off by default, and is not part of the recommended options.

### Which objects cause the loss over the whole scene?

A diagnosis of the failed criterion, not a change of the method. **The protocol below was
written before any of these scores were computed.** Drives 0005 and 0017, seeds 0 to 2, with the
settings of `full`; 0018 and 0060 are left out. The whole scene is the main area.

The map is trained with `rest`. Just before predicting, the velocities of some tracks are
replaced by those of the same tracks in the map trained with `measured`. Clusters, weights, and
`P` stay those of `rest`.

| Name | Tracks with the velocity of `measured` |
|---|---|
| `rest` | none |
| `swap_labelled` | labelled moving objects (at least half of the hinges in a label box) |
| `swap_short` | other objects with 1 to 3 measurements |
| `swap_long` | other objects with 4 measurements |
| `swap_all` | all |
| `measured` | the map trained with `measured` |

Criteria:

- The loss is `L = F(rest) - F(measured)` over the whole scene at `t* = 10`, from unrounded means
  over the seeds. The share of a group is `(F(rest) - F(swap)) / L`, and that of training
  `(F(swap_all) - F(measured)) / L`. The groups overlap in space, so the shares need not add up to
  1; the difference is given.
- An item with a share of at least 0.5 on both drives and the same sign for all three seeds is
  called the main reason. Otherwise the drives are described separately. The threshold is an
  arbitrary choice.
- If `swap_short` is the main reason, one improved option may be proposed, once, with new criteria
  set in advance. With any other outcome the option stays as it is.
- The results are only used if `rest` and `measured` reproduce the earlier tables to three
  decimals, both maps have the same tracks and numbers of measurements in every run, and all
  settings that share the map of `rest` agree at `t* = 0`.

Known from a count without scores (seed 0): the tracks and measurements are the same with both
options. Other objects with 1 to 3 measurements hold about 10 % of the hinges, but their
velocities change most. For those with one measurement, the share of hinges faster than 0.5 m/s
rises from 0.31 to 0.61 in 0005 and from 0.31 to 0.40 in 0017. With four measurements it rises by
0.01 to 0.02. The other objects may include moving ones without a label.

#### Results

All 90 runs finished. `rest` and `measured` reproduce the earlier tables, the tracks and
measurements are the same in every run, and the settings with a shared map agree at `t* = 0`.

**Other objects with four measurements are the main reason**: they account for 0.62 of the loss
in 0005 and 0.92 in 0017, with the same sign for every seed. By the rule set in advance, no
improved option is proposed, and `measured` stays as it is, off by default.

- Objects with 1 to 3 measurements have a share of 0.62 in 0005, but only 0.22 in 0017. Applying
  the option later in a track would therefore not remove most of the loss in 0017.
- The labelled objects gain, also over the whole scene (+0.0008 and +0.0011). Near moving objects
  nearly all of the gain comes from them.
- The long tracks change little per object, but hold about 90 % of the hinges. With `swap_long`,
  fewer points are predicted correctly and more falsely, on both drives.
- Training with other velocities explains only 0.11 and 0.06, and the groups hardly overlap.
- The losses are small (0.0022 and 0.0053), so the shares are uncertain, mostly in 0005.

Starting at rest acts as a weak pull towards zero velocity. This hurts objects that move. It
probably helps those that do not, in which case the gain and the loss have the same origin; how
many of the long tracks are really static was not checked. Telling the two kinds apart is what [`moving_share`](deviations.md#options-for-segmentation-and-static-structure) tries
to do; it was not combined with `measured` here.

Change of the F-measure over the whole scene at `t* = 10` against `rest`, mean (seeds), and share
of the loss:

| | 0005 | 0005, share | 0017 | 0017, share |
|---|---|---|---|---|
| `swap_labelled` | +0.0008 (+0.0009, +0.0009, +0.0007) | -0.35 | +0.0011 (+0.0013, +0.0011, +0.0010) | -0.21 |
| `swap_short` | -0.0014 (-0.0008, -0.0014, -0.0020) | +0.62 | -0.0012 (-0.0008, -0.0013, -0.0014) | +0.22 |
| `swap_long` | -0.0014 (-0.0009, -0.0019, -0.0013) | +0.62 | -0.0049 (-0.0034, -0.0048, -0.0065) | +0.92 |
| `swap_all` | -0.0020 (-0.0009, -0.0024, -0.0027) | +0.89 | -0.0050 (-0.0029, -0.0050, -0.0072) | +0.94 |
| `measured` | -0.0022 (-0.0012, -0.0025, -0.0030) | +1.00 | -0.0053 (-0.0033, -0.0053, -0.0074) | +1.00 |
| Training | -0.0003 (-0.0004, -0.0001, -0.0003) | +0.11 | -0.0003 (-0.0004, -0.0003, -0.0002) | +0.06 |
| Overlap of the groups | -0.0000 (-0.0000, +0.0000, -0.0000) | +0.00 | -0.0001 (+0.0001, -0.0000, -0.0002) | +0.01 |

Change of the numbers of points predicted as occupied over the whole scene at `t* = 10`, summed
over seeds:

| | 0005, correct | 0005, false | 0017, correct | 0017, false |
|---|---|---|---|---|
| `swap_labelled` | -37 | -1531 | +235 | -194 |
| `swap_short` | -525 | +1489 | -272 | +137 |
| `swap_long` | -774 | +982 | -1084 | +715 |
| `swap_all` | -1359 | +904 | -1129 | +673 |
| `measured` | -1328 | +1441 | -1144 | +854 |

The same near moving objects, where the shares refer to the gain:

| | 0005 | 0005, share | 0017 | 0017, share |
|---|---|---|---|---|
| `swap_labelled` | +0.0125 (+0.0147, +0.0121, +0.0106) | +0.86 | +0.0295 (+0.0308, +0.0310, +0.0266) | +1.01 |
| `swap_short` | +0.0005 (+0.0001, +0.0004, +0.0008) | +0.03 | -0.0013 (+0.0002, -0.0018, -0.0024) | -0.05 |
| `swap_long` | -0.0002 (-0.0001, -0.0011, +0.0005) | -0.02 | +0.0011 (+0.0025, +0.0017, -0.0010) | +0.04 |
| `swap_all` | +0.0125 (+0.0146, +0.0112, +0.0118) | +0.87 | +0.0291 (+0.0333, +0.0307, +0.0232) | +1.00 |
| `measured` | +0.0145 (+0.0171, +0.0127, +0.0136) | +1.00 | +0.0291 (+0.0353, +0.0269, +0.0251) | +1.00 |
| Training | +0.0019 (+0.0024, +0.0015, +0.0018) | +0.13 | -0.0000 (+0.0019, -0.0038, +0.0019) | -0.00 |
| Overlap of the groups | -0.0001 (-0.0001, -0.0002, -0.0001) | -0.01 | -0.0001 (-0.0003, -0.0002, +0.0001) | -0.00 |

F-measure over the whole scene, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| `rest` | 0.809 | 0.803 | 0.777 | 0.745 | 0.696 | 0.659 |
| `swap_labelled` | 0.809 | 0.803 | 0.778 | 0.746 | 0.696 | 0.660 |
| `swap_short` | 0.809 | 0.803 | 0.777 | 0.745 | 0.694 | 0.658 |
| `swap_long` | 0.809 | 0.803 | 0.777 | 0.745 | 0.694 | 0.658 |
| `swap_all` | 0.809 | 0.803 | 0.777 | 0.744 | 0.694 | 0.657 |
| `measured` | 0.809 | 0.802 | 0.776 | 0.744 | 0.694 | 0.657 |
| **0017** | | | | | | |
| `rest` | 0.742 | 0.741 | 0.725 | 0.699 | 0.642 | 0.604 |
| `swap_labelled` | 0.742 | 0.742 | 0.726 | 0.700 | 0.644 | 0.605 |
| `swap_short` | 0.742 | 0.742 | 0.725 | 0.699 | 0.641 | 0.603 |
| `swap_long` | 0.742 | 0.741 | 0.725 | 0.696 | 0.635 | 0.599 |
| `swap_all` | 0.742 | 0.742 | 0.725 | 0.697 | 0.636 | 0.599 |
| `measured` | 0.742 | 0.742 | 0.726 | 0.696 | 0.636 | 0.598 |

F-measure near moving objects, means over the seeds:

| t* = | 0 | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| **0005** | | | | | | |
| `rest` | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.277 |
| `swap_labelled` | 0.715 | 0.685 | 0.609 | 0.503 | 0.355 | 0.289 |
| `swap_short` | 0.715 | 0.682 | 0.600 | 0.495 | 0.338 | 0.277 |
| `swap_long` | 0.715 | 0.682 | 0.600 | 0.494 | 0.338 | 0.276 |
| `swap_all` | 0.715 | 0.685 | 0.608 | 0.504 | 0.355 | 0.289 |
| `measured` | 0.717 | 0.690 | 0.614 | 0.508 | 0.357 | 0.291 |
| **0017** | | | | | | |
| `rest` | 0.781 | 0.740 | 0.678 | 0.567 | 0.387 | 0.299 |
| `swap_labelled` | 0.781 | 0.744 | 0.700 | 0.598 | 0.430 | 0.328 |
| `swap_short` | 0.781 | 0.743 | 0.685 | 0.571 | 0.390 | 0.297 |
| `swap_long` | 0.781 | 0.740 | 0.678 | 0.568 | 0.387 | 0.300 |
| `swap_all` | 0.781 | 0.747 | 0.706 | 0.602 | 0.433 | 0.328 |
| `measured` | 0.788 | 0.754 | 0.716 | 0.605 | 0.437 | 0.328 |

The scripts were one-off and are not in the repository.
