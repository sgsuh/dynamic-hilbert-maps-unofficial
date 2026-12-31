# Dynamic Hilbert Maps (unofficial)

This is an **unofficial** reimplementation of the paper below. It is not
affiliated with or endorsed by the authors or their institutions, and it does
not use their code.

> V. Guizilini, R. Senanayake, and F. Ramos, "Dynamic Hilbert Maps: Real-Time
> Occupancy Predictions in Changing Environments," ICRA 2019.
> [arXiv:1912.02149](https://arxiv.org/abs/1912.02149)

```bibtex
@inproceedings{guizilini2019dynamic,
  title     = {Dynamic Hilbert Maps: Real-Time Occupancy Predictions in Changing Environments},
  author    = {Guizilini, Vitor and Senanayake, Ransalu and Ramos, Fabio},
  booktitle = {2019 International Conference on Robotics and Automation (ICRA)},
  pages     = {4091--4097},
  year      = {2019},
  organization = {IEEE}
}
```

## Status

The method is implemented for planar motion and evaluated on synthetic 2D scenes
and on four KITTI drives. **The paper's prediction results are not reproduced:**
followed literally, the dynamic map (DHM) predicts worse than a static Hilbert map
(HM) on all four. With five options that are not in the paper, it is better than the
static map on all four. The options are off by default. They were developed on
synthetic scenes and drives 0005 and 0017; 0018 and 0060 were only used for testing.

F-measure ten scans (1 s) ahead, means over three seeds:

| Drive | Near moving objects: HM | DHM, options | Whole scene: HM | DHM, options |
|---|---|---|---|---|
| 0005, moving sensor | 0.071 | 0.277 | 0.621 | 0.659 |
| 0017, static sensor | 0.000 | 0.299 | 0.566 | 0.604 |
| 0018, moving sensor | 0.120 | 0.356 | 0.486 | 0.552 |
| 0060, static sensor | 0.009 | 0.506 | 0.790 | 0.824 |

The paper reports 0.625 (moving sensor) and 0.649 (static sensor) for its dynamic areas.
Its sequences and scoring areas are not published, so the numbers are not directly
comparable.

What the experiments show so far:

- **Four of the five options matter** on every drive: smaller filter noise, a weight
  decay that does not compound, a longer link distance, and matching that allows
  objects to split and merge. The noise and the decay matter most.
- **Wrong motion is the largest known cause of the drop at long horizons.** Moving the
  labelled objects along their true paths recovers 62 % of the drop in 0005 and 49 % in
  0017. Surfaces that were not seen in training and the growing uncertainty explain
  little.
- **Speeds are estimated too low**, partly because the filter starts at rest. Starting at
  the first measured velocity (`--initial-velocity measured`) helps near moving objects,
  but narrowly failed its criterion for the whole scene, so it is not recommended.

Known limits:

- The motion model has a constant velocity, as in the paper. In 0005, turning and
  changes of speed limit the predictions even with good velocities.
- With the options, an update takes 1.4 to 1.9 s on KITTI, 12 to 16 times as long as in
  the paper (10 to 14 times with `--threads 4`). This is not real time.
- The scores near moving objects rest on few objects, only three in 0060.
- The causes were examined on 0005 and 0017 only.

All results, including the negative ones, are in [docs/results.md](docs/results.md).
Differences from the paper and values it does not report are tracked in
[docs/deviations.md](docs/deviations.md).

## Development

Everything runs in Docker (with Compose v2); no host Python is needed.

```bash
docker compose build
docker compose run --rm dev                       # run the tests
docker compose run --rm dev ruff check .          # lint
docker compose run --rm dev ruff format --check . # check formatting
docker compose run --rm dev bash                  # open a shell

# Plot the synthetic scene to outputs/synthetic_2d.png
docker compose run --rm dev python scripts/plot_synthetic.py

# Plot static maps to outputs/static_map.png, and evaluate them as in Table II
docker compose run --rm dev python scripts/plot_static.py
docker compose run --rm dev python scripts/evaluate_static.py

# Evaluate segmentation, association, and ICP
docker compose run --rm dev python scripts/evaluate_motion.py

# Measure motion prediction error and weight decay
docker compose run --rm dev python scripts/evaluate_uncertainty.py --link-ratio 2

# Compare future predictions with the static map, as in Table I
docker compose run --rm dev python scripts/evaluate_prediction.py
docker compose run --rm dev python scripts/evaluate_tracking.py

# Measure how long the stages of a map update take
docker compose run --rm dev python scripts/benchmark_update.py
```

### KITTI data

The loader reads "synced+rectified" drives of the
[KITTI raw dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php). It has
been used with drives 0005, 0017, 0018, and 0060 of 2011_09_26 (see
[docs/results.md](docs/results.md)). The dataset is not part of this repository and is **not covered by its MIT license**: it is published under
CC BY-NC-SA 3.0 and may not be used commercially.

1. Log in on the KITTI website and download the synced+rectified data and the
   tracklets of a drive, and the calibration files of its date.
2. Put the archives in `data/kitti/` without unpacking them.
3. Extract the LiDAR, GPS/IMU, calibration, and label files (no images):

```bash
docker compose run --rm dev python scripts/prepare_kitti.py
docker compose run --rm dev python scripts/plot_kitti.py   # writes outputs/kitti.png
docker compose run --rm dev python scripts/evaluate_kitti.py --drive 0017  # about 2 minutes
```

This uses the settings of the paper. For the five options of the table above, add:

```bash
--link-ratio 2 --noise 0.001 --weight-decay incremental --density-check same_class --matching grouped
```

The table also uses `--seed` 0 to 2, `--whole-scene`, and `--start-step 8` for drives 0005
and 0018 (4, the default, for the others).

If you use the data, cite A. Geiger, P. Lenz, C. Stiller, and R. Urtasun, "Vision
meets Robotics: The KITTI Dataset," IJRR 2013.

### Container user

The container runs as UID/GID 1000. If yours differ, set `DHM_UID` and `DHM_GID`
in a `.env` file. Put datasets in `data/` and results in `outputs/`; git ignores
both.

## License

[MIT](LICENSE)
