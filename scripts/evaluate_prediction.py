"""Evaluate future occupancy predictions on the synthetic scene, as in Table I.

Starting from an empty map, five consecutive frames are incorporated. The map is
then queried ``t*`` steps ahead without new data and compared with the scan of
that later frame. The static baseline (HM) is trained on the fifth frame only.

As in the paper, only areas with dynamic motion count, but here they are defined
by the simulation: the bounding box of each vehicle's true path from ``t* = 0`` to
the largest ``t*``, extended by one meter. Test scans use other noise and other
free samples than the training scans. Counts are summed over all runs before the
F-measure is computed.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product, repeat
from pathlib import Path

import numpy as np

from dhm.dhm import DhmConfig, DynamicHilbertMap
from dhm.hilbert_map import HilbertMap, StaticMapConfig
from dhm.motion import MotionConfig
from dhm.synthetic import SyntheticScene

N_TRAINING_FRAMES = 5
AREA_MARGIN = 1.0


def in_dynamic_area(scene: SyntheticScene, points: np.ndarray, first: int, last: int):
    """Return a mask of points near the true path of any moving object."""
    mask = np.zeros(len(points), dtype=bool)
    for box in scene.objects:
        if box.is_dynamic:
            corners = np.concatenate([box.corners(k * scene.dt) for k in range(first, last + 1)])
            low, high = corners.min(axis=0) - AREA_MARGIN, corners.max(axis=0) + AREA_MARGIN
            mask |= np.all((points >= low) & (points <= high), axis=1)
    return mask


def count(labels: np.ndarray, probabilities: np.ndarray) -> list[int]:
    """Return true positives, predicted positives, and actual positives."""
    predicted, actual = probabilities > 0.5, labels == 1
    return [np.sum(predicted & actual), predicted.sum(), actual.sum()]


def free_space_variants(config: DhmConfig, half_lives: list[float]) -> dict[str, DhmConfig]:
    """Return the configurations that differ only in how predictions treat free space."""
    variants = {"DHM": config}
    for half_life in half_lives:
        variants[f"DHM, fade {half_life:g}"] = replace(config, free_half_life=half_life)
    if half_lives:
        variants["DHM, yield"] = replace(config, free_yields=True)
    for half_life in half_lives:
        variants[f"DHM, yield, fade {half_life:g}"] = replace(
            config, free_yields=True, free_half_life=half_life
        )
    return variants


def run(scene, static, motion, configs, horizons, whole_scene, case):
    """Return counts of shape (1 + configs, horizons, 3) and the mean update time.

    The first row is HM. The configurations must only differ in the free-space
    options, which do not affect training, so all of them share one trained map.
    """
    start, seed = case
    training = replace(scene, seed=2 * seed)
    testing = replace(scene, seed=2 * seed + 1, n_free_beams=None)
    rng = np.random.default_rng([seed, start])
    dynamic, times = DynamicHilbertMap(static, motion, configs[0]), []
    for index in range(start, start + N_TRAINING_FRAMES):
        data = training.frame(index).labelled_points()
        begin = time.perf_counter()
        dynamic.update(*data, scene.dt, rng)
        times.append(time.perf_counter() - begin)
    baseline = HilbertMap.from_points(*data, static, rng)

    counts = np.zeros((1 + len(configs), len(horizons), 3), dtype=int)
    for column, horizon in enumerate(horizons):
        points, labels = testing.frame(index + horizon).labelled_points()
        if not whole_scene:
            area = in_dynamic_area(scene, points, index, index + max(horizons))
            points, labels = points[area], labels[area]
        counts[0, column] = count(labels, baseline.predict(points))
        for row, config in enumerate(configs, start=1):
            dynamic.config = config
            counts[row, column] = count(labels, dynamic.predict(points, horizon, scene.dt))
    return counts, 1000 * np.mean(times[1:])


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that select the configurations and the horizons."""
    parser.add_argument("--static", type=Path, default=Path("configs/static_map.yaml"))
    parser.add_argument("--motion", type=Path, default=Path("configs/motion.yaml"))
    parser.add_argument("--dhm", type=Path, default=Path("configs/dhm.yaml"))
    parser.add_argument("--link-ratio", type=float, help="override link_distance_ratio")
    parser.add_argument("--min-clusters", type=int, help="override min_clusters (n_c)")
    parser.add_argument("--matching", choices=["closest", "grouped"])
    parser.add_argument("--moving-share", type=float, help="override moving_share")
    parser.add_argument("--moving-history", type=int, help="override moving_history")
    parser.add_argument("--resting-share", type=float, help="override resting_share")
    parser.add_argument("--noise", type=float, help="override Q = R (default: r_c)")
    parser.add_argument("--initial-velocity", choices=["rest", "measured"])
    parser.add_argument("--weight-decay", choices=["paper", "incremental"])
    parser.add_argument("--density-check", choices=["all", "same_class"])
    parser.add_argument("--no-warm-start", action="store_true")
    parser.add_argument("--threads", type=int, help="override threads, for each worker")
    parser.add_argument(
        "--half-lives",
        type=float,
        nargs="+",
        default=[],
        help="also evaluate the free-space options with these half-lives (steps)",
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[0, 1, 3, 5, 8, 10])


def load_models(args: argparse.Namespace) -> tuple[StaticMapConfig, MotionConfig, DhmConfig]:
    """Read the configurations and apply the overrides from the command line."""
    static = StaticMapConfig.from_yaml(args.static)
    if args.threads is not None:
        static = replace(static, threads=args.threads)
    motion = MotionConfig.from_yaml(args.motion)
    config = DhmConfig.from_yaml(args.dhm)
    if args.link_ratio:
        motion = replace(motion, link_distance_ratio=args.link_ratio)
    if args.min_clusters:
        motion = replace(motion, min_clusters=args.min_clusters)
    if args.matching:
        motion = replace(motion, matching=args.matching)
    if args.moving_share:
        motion = replace(motion, moving_share=args.moving_share)
    if args.resting_share:
        motion = replace(motion, resting_share=args.resting_share)
    if args.moving_history:
        motion = replace(motion, moving_history=args.moving_history)
    if args.noise:
        model = replace(motion.motion_model, process_noise=args.noise, observation_noise=args.noise)
        motion = replace(motion, motion_model=model)
    if args.initial_velocity:
        model = replace(motion.motion_model, initial_velocity=args.initial_velocity)
        motion = replace(motion, motion_model=model)
    if args.weight_decay:
        config = replace(config, weight_decay=args.weight_decay)
    if args.density_check:
        config = replace(config, density_check=args.density_check)
    if args.no_warm_start:
        config = replace(config, warm_start=False)
    return static, motion, config


def print_tables(counts: np.ndarray, names: list[str], horizons: list[int]) -> None:
    """Print scores from counts of shape (names, horizons, 3)."""
    correct, predicted, actual = np.moveaxis(counts, -1, 0)
    tables = {
        "F-measure": 2 * correct / (predicted + actual),
        "Precision": correct / np.maximum(predicted, 1),
        "Recall": correct / actual,
    }
    for title, table in tables.items():
        print(f"\n| {title} at t* = | " + " | ".join(map(str, horizons)) + " |")
        print("|---" * (len(horizons) + 1) + "|")
        for name, row in zip(names, table, strict=True):
            print(f"| {name} | " + " | ".join(f"{value:.3f}" for value in row) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("configs/synthetic_2d.yaml"))
    add_model_arguments(parser)
    parser.add_argument("--start-step", type=int, default=4, help="interval of starting frames")
    parser.add_argument(
        "--whole-scene", action="store_true", help="score all test points, not only dynamic areas"
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    scene = SyntheticScene.from_yaml(args.scene)
    static, motion, config = load_models(args)

    last_start = scene.n_frames - N_TRAINING_FRAMES - max(args.horizons)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    cases = list(product(range(0, last_start + 1, args.start_step), seeds))
    variants = free_space_variants(config, args.half_lives)
    shared = [
        repeat(x)
        for x in (scene, static, motion, list(variants.values()), args.horizons, args.whole_scene)
    ]
    with ProcessPoolExecutor(args.workers) as executor:
        counts, times = zip(*executor.map(run, *shared, cases), strict=True)
    noise = motion.motion_model.process_noise or static.cluster_resolution
    print(
        f"{len(cases)} runs, link = {motion.link_distance_ratio:g} r_c, Q = {noise:g}, {config}, "
        f"update {np.mean(times):.0f} ms"
    )
    print_tables(np.sum(counts, axis=0), ["HM", *variants], args.horizons)


if __name__ == "__main__":
    main()
