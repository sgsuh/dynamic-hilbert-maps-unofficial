"""Evaluate the static map for several cluster resolutions, as in Table II.

Each trial draws a random frame and noise seed of the synthetic scene, trains on
a random 80% of the beams, and tests on the returns and free samples of the
others. The paper does not describe its test points, and its data are real scans,
so only trends can be compared with Table II, not values.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

import numpy as np

from dhm.hilbert_map import HilbertMap, StaticMapConfig
from dhm.metrics import evaluate
from dhm.synthetic import SyntheticScene

COLUMNS = ("clusters", "auc", "nll", "accuracy", "f_measure", "time_ms")


def run_trial(scene: SyntheticScene, config: StaticMapConfig, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    frame = replace(scene, seed=int(rng.integers(2**31))).frame(int(rng.integers(scene.n_frames)))
    n_beams = len(frame.ranges)
    test_beams = np.zeros(n_beams, dtype=bool)
    test_beams[rng.choice(n_beams, n_beams // 5, replace=False)] = True

    train = frame.labelled_points(~test_beams)
    start = time.perf_counter()
    hilbert_map = HilbertMap.from_points(*train, config, rng)
    elapsed = time.perf_counter() - start

    points, labels = frame.labelled_points(test_beams)
    metrics = evaluate(labels, hilbert_map.predict(points))
    row = {"clusters": len(hilbert_map.weights), "time_ms": 1000 * elapsed, **metrics}
    return [row[name] for name in COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("configs/synthetic_2d.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/static_map.yaml"))
    parser.add_argument(
        "--resolutions", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10]
    )
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    scene = SyntheticScene.from_yaml(args.scene)
    config = StaticMapConfig.from_yaml(args.config)
    print("| r_c (m) | " + " | ".join(COLUMNS) + " |")
    print("|---" * (len(COLUMNS) + 1) + "|")
    with ProcessPoolExecutor(args.workers) as executor:
        for resolution in args.resolutions:
            current = replace(config, cluster_resolution=resolution)
            # The same seeds, hence the same scans, are used for every resolution.
            rows = executor.map(run_trial, repeat(scene), repeat(current), range(args.trials))
            clusters, *metrics, elapsed = np.mean(list(rows), axis=0)
            values = " | ".join(f"{value:.3f}" for value in metrics)
            print(f"| {resolution:g} | {clusters:.0f} | {values} | {elapsed:.0f} |", flush=True)


if __name__ == "__main__":
    main()
