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
followed literally, the dynamic map predicts worse than a static one on all four.
Variants that are not in the paper make it better than the static map. They were
developed on two of the drives, and the advantage also holds on the other two, which
were only used for testing. Near moving objects, the F-measure ten steps ahead is 0.28
to 0.51, against more than 0.6 in the paper.
Results are in [docs/results.md](docs/results.md).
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

If you use the data, cite A. Geiger, P. Lenz, C. Stiller, and R. Urtasun, "Vision
meets Robotics: The KITTI Dataset," IJRR 2013.

### Container user

The container runs as UID/GID 1000. If yours differ, set `DHM_UID` and `DHM_GID`
in a `.env` file. Put datasets in `data/` and results in `outputs/`; git ignores
both.

## License

[MIT](LICENSE)
