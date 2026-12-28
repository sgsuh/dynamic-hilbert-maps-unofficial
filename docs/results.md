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
