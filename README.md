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

The static Hilbert map (Section II of the paper) and a synthetic 2D LiDAR
simulator are implemented, as well as object segmentation, association, sparse
ICP, the Kalman filter, and uncertainty propagation (Sections III-A to III-D).
They are not yet combined into the accumulated map, so there are no occupancy
predictions. Results are in [docs/results.md](docs/results.md).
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
```

The container runs as UID/GID 1000. If yours differ, set `DHM_UID` and `DHM_GID`
in a `.env` file. Put datasets in `data/` and results in `outputs/`; git ignores
both.

## License

[MIT](LICENSE)
