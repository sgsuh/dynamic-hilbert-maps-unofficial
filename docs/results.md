# Results

## Static map on synthetic data

Command: `python scripts/evaluate_static.py` (100 trials per row). Each trial
uses a random frame and noise seed, trains on 80% of the beams, and tests on the
returns and free samples of the other 20%.

| `r_c` (m) | Clusters | AUC | NLL | Accuracy | F-measure | Update time (ms) |
|---|---|---|---|---|---|---|
| 0.05 | 10020 | 0.990 | 0.271 | 0.996 | 0.897 | 372 |
| 0.1 | 9494 | 0.990 | 0.270 | 0.996 | 0.897 | 339 |
| 0.25 | 7257 | 0.993 | 0.228 | 0.996 | 0.913 | 290 |
| 0.5 | 3910 | 0.998 | 0.084 | 0.997 | 0.935 | 231 |
| 1 | 1404 | 0.999 | 0.024 | 0.998 | 0.941 | 169 |
| 2 | 425 | 0.999 | 0.014 | 0.997 | 0.928 | 131 |
| 5 | 90 | 0.997 | 0.019 | 0.993 | 0.821 | 111 |
| 10 | 31 | 0.978 | 0.042 | 0.985 | 0.513 | 99 |

The values are **not comparable** with Table II of the paper, which uses real
scans and does not describe its test points. Update time covers clustering,
features, and training in single-threaded Python, measured with 10 trials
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
