"""Evaluate future occupancy predictions on KITTI raw drives, as in Table III.

Five consecutive scans are incorporated into an empty map, which is then queried
``t*`` scans ahead without new data. The static baseline (HM) is trained on the
fifth scan only.

The paper scores manually selected areas with dynamic motion, which are not
published. Here, the area is the union of the labelled boxes, extended by a margin,
of every object that moved, from ``t* = 0`` to the largest ``t*``. It is the same
for every ``t*``. A fraction of the rays of every scan is kept out of training, and
only those rays are scored. Counts are summed over all runs before the F-measure is
computed.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

import numpy as np
from evaluate_prediction import (
    N_TRAINING_FRAMES,
    add_model_arguments,
    count,
    free_space_variants,
    load_models,
    print_tables,
)

from dhm.dhm import DynamicHilbertMap
from dhm.hilbert_map import HilbertMap
from dhm.kitti import KittiConfig, KittiSequence, Tracklet, invert_transform, transform_points


def moving_tracklets(sequence: KittiSequence, min_speed: float) -> list[Tracklet]:
    """Return the labelled objects whose net speed over their track is high enough."""
    return [t for t in sequence.tracklets() if t.net_speed(sequence) >= min_speed]


def in_dynamic_area(
    points: np.ndarray,
    sequence: KittiSequence,
    moving: list[Tracklet],
    frames: range,
    margin: float,
) -> np.ndarray:
    """Return a mask of world points near a moving object at any of the frames."""
    mask = np.zeros(len(points), dtype=bool)
    for frame in frames:
        local = transform_points(invert_transform(sequence.poses[frame]), points)
        for tracklet in moving:
            if tracklet.is_labelled(frame):
                mask |= tracklet.contains(local, frame, margin)
    return mask


def run(sequence, models, configs, args, start):
    """Return counts of shape (areas, 1 + configs, horizons, 3) and update times.

    The areas are the dynamic area and, if requested, the whole scene. Times are in
    seconds. The first row is HM. The configurations must only differ in the free-space
    options, which do not affect training, so all of them share one trained map.
    """
    static, motion, _ = models
    rng = np.random.default_rng([args.seed, start])
    dynamic, times = DynamicHilbertMap(static, motion, configs[0]), []
    last = start + N_TRAINING_FRAMES - 1
    for index in range(start, last + 1):
        data = sequence.split(index, args.test_fraction)[0].labelled_points()
        dt = sequence.times[index] - sequence.times[index - 1] if index > start else 0.0
        begin = time.perf_counter()
        dynamic.update(*data, dt, rng)
        times.append(time.perf_counter() - begin)
    baseline = HilbertMap.from_points(*data, static, rng)

    moving = moving_tracklets(sequence, args.min_speed)
    area = range(last, last + max(args.horizons) + 1)
    shape = (1 + args.whole_scene, 1 + len(configs), len(args.horizons), 3)
    counts = np.zeros(shape, dtype=int)
    for column, horizon in enumerate(args.horizons):
        test = sequence.split(last + horizon, args.test_fraction)[1]
        points, labels = test.labelled_points()
        mask = in_dynamic_area(points, sequence, moving, area, args.area_margin)
        if not args.whole_scene:
            points, labels, mask = points[mask], labels[mask], mask[mask]
        dt = (sequence.times[last + horizon] - sequence.times[last]) / max(horizon, 1)
        probabilities = [baseline.predict(points)]
        for config in configs:
            dynamic.config = config
            probabilities.append(dynamic.predict(points, horizon, dt))
        for row, values in enumerate(probabilities):
            counts[0, row, column] = count(labels[mask], values[mask])
            if args.whole_scene:
                counts[1, row, column] = count(labels, values)
    return counts, times


def start_frames(sequence: KittiSequence, args: argparse.Namespace) -> list[int]:
    """Return starts whose whole prediction interval has a labelled moving object."""
    moving = moving_tracklets(sequence, args.min_speed)
    starts = []
    for start in range(0, len(sequence.poses), args.start_step):
        last = start + N_TRAINING_FRAMES - 1
        end = last + max(args.horizons)
        available = set(range(start, end + 1)) <= set(sequence.frames)
        if available and all(
            any(t.is_labelled(frame) for t in moving) for frame in range(last, end + 1)
        ):
            starts.append(start)
    return starts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/kitti/raw"))
    parser.add_argument("--date", default="2011_09_26")
    parser.add_argument("--drive", default="0017")
    parser.add_argument("--kitti", type=Path, default=Path("configs/kitti.yaml"))
    add_model_arguments(parser)
    parser.add_argument("--free-rays", type=int, help="override free_rays")
    parser.add_argument("--min-speed", type=float, default=0.5, help="m/s, for moving objects")
    parser.add_argument("--area-margin", type=float, default=1.0, help="meters around the boxes")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument(
        "--whole-scene", action="store_true", help="also score all test points of the scene"
    )
    parser.add_argument("--start-step", type=int, default=4, help="interval of starting scans")
    parser.add_argument("--max-runs", type=int, help="only evaluate the first runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    kitti = KittiConfig.from_yaml(args.kitti)
    if args.free_rays is not None:
        kitti = replace(kitti, free_rays=args.free_rays)
    sequence = KittiSequence(args.root, args.date, args.drive, kitti)
    models = load_models(args)
    variants = free_space_variants(models[2], args.half_lives)
    starts = start_frames(sequence, args)[: args.max_runs]
    if not starts:
        raise SystemExit("no scans with a labelled moving object")
    shared = [repeat(x) for x in (sequence, models, list(variants.values()), args)]
    with ProcessPoolExecutor(args.workers) as executor:
        counts, times = zip(*executor.map(run, *shared, starts), strict=True)
    print(f"Drive {args.drive}, {len(starts)} runs, {models[1]}, {models[2]}")
    print("Seconds per update:", " ".join(f"{t:.1f}" for t in np.mean(times, axis=0)))
    areas = ["Near moving objects", "Whole scene"]
    for area, table in zip(areas, np.sum(counts, axis=0), strict=False):
        print(f"\n{area}, occupied test points:", " ".join(map(str, table[0, :, 2])))
        print_tables(table, ["HM", *variants], args.horizons)


if __name__ == "__main__":
    main()
