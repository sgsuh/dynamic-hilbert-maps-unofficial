"""Evaluate segmentation, association, and ICP on the synthetic scene.

Every pair of consecutive frames is processed for each link distance. The true
object of a cluster is that of its nearest return, and the true object of a
segment is the majority over its clusters. A vehicle segment is mixed if it also
contains clusters of another object. Displacement errors are averaged over
the matched vehicle segments, weighted by their number of clusters. The last
error is that of static segments, which should not move, weighted the same way.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dhm.association import NO_MATCH, NO_OBJECT, compare_places
from dhm.clustering import quick_means
from dhm.hilbert_map import StaticMapConfig
from dhm.motion import MotionConfig, MotionEvidence, estimate_motion
from dhm.synthetic import SyntheticScene


def observe(scene: SyntheticScene, static: StaticMapConfig, motion: MotionConfig, index: int):
    """Return cluster means, segment labels, true object indices, and free clusters."""
    frame = scene.frame(index)
    resolution = static.cluster_resolution
    rng = np.random.default_rng([scene.seed, index])
    radii = static.inner_radius_ratio * resolution, static.outer_radius_ratio * resolution
    means = quick_means(frame.occupied, *radii, static.min_points, rng).means
    free = quick_means(frame.free, *radii, static.min_points, rng).means
    truth = frame.object_ids[frame.hit][cKDTree(frame.occupied).query(means)[1]]
    return means, motion.segment(means, resolution), truth, free


def evaluate_seed(scene, static, motion, seed: int) -> dict[str, list]:
    scene = replace(scene, seed=seed)
    frames = [observe(scene, static, motion, k) for k in range(scene.n_frames)]
    vehicles = [i for i, box in enumerate(scene.objects) if box.is_dynamic]
    radius = static.cluster_resolution
    rows = {key: [] for key in ("pieces", "dropped", "mixed", "correct", "error", "static", "time")}
    for (means, labels, truth, free), (next_means, next_labels, next_truth, next_free) in zip(
        frames[:-1], frames[1:], strict=True
    ):
        for vehicle in vehicles:
            own = labels[truth == vehicle]
            if len(own):
                rows["pieces"].append(len(np.unique(own[own != NO_OBJECT])))
                rows["dropped"].append(np.mean(own == NO_OBJECT))
        start = time.perf_counter()
        evidence = (
            [MotionEvidence(labels, *compare_places(means, next_means, next_free, radius))],
            [MotionEvidence(next_labels, *compare_places(next_means, means, free, radius))],
        )
        association, transforms = estimate_motion(
            means,
            labels,
            next_means,
            next_labels,
            motion,
            evidence,
        )
        rows["time"].append(1000 * (time.perf_counter() - start))
        for segment, target in enumerate(association.target):
            members = labels == segment
            counts = np.bincount(truth[members])
            if counts[[v for v in vehicles if v < len(counts)]].any():
                rows["mixed"].append(np.count_nonzero(counts) > 1)
            owner = counts.argmax()
            if target == NO_MATCH:
                continue
            shift = transforms[segment].displacement(means[members].mean(axis=0))
            if owner not in vehicles:
                rows["static"].append((np.linalg.norm(shift), members.sum()))
                continue
            matched = np.bincount(next_truth[next_labels == target]).argmax()
            rows["correct"].append(matched == owner)
            expected = np.array(scene.objects[owner].velocity) * scene.dt
            rows["error"].append((np.linalg.norm(shift - expected), members.sum()))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("configs/synthetic_2d.yaml"))
    parser.add_argument("--static", type=Path, default=Path("configs/static_map.yaml"))
    parser.add_argument("--motion", type=Path, default=Path("configs/motion.yaml"))
    parser.add_argument("--link-ratios", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    parser.add_argument("--initialization", choices=["centroid", "identity"])
    parser.add_argument("--matching", choices=["closest", "grouped"])
    parser.add_argument(
        "--moving-share", type=float, help="override moving_share (compares two frames only)"
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    scene = SyntheticScene.from_yaml(args.scene)
    static = StaticMapConfig.from_yaml(args.static)
    motion = MotionConfig.from_yaml(args.motion)
    if args.initialization:
        motion = replace(motion, icp=replace(motion.icp, initialization=args.initialization))
    if args.matching:
        motion = replace(motion, matching=args.matching)
    if args.moving_share:
        motion = replace(motion, moving_share=args.moving_share)
    speeds = [np.hypot(*box.velocity) * scene.dt for box in scene.objects if box.is_dynamic]
    print(f"True vehicle displacements per frame (m): {', '.join(f'{s:.3f}' for s in speeds)}\n")
    header = (
        "link / r_c",
        "segments per vehicle",
        "vehicle clusters dropped (%)",
        "mixed vehicle segments (%)",
        "correct matches (%)",
        "mean error (m)",
        "median error (m)",
        "static error (m)",
        "time (ms)",
    )
    print("| " + " | ".join(header) + " |\n" + "|---" * len(header) + "|")
    with ProcessPoolExecutor(args.workers) as executor:
        for ratio in args.link_ratios:
            current = replace(motion, link_distance_ratio=ratio)
            results = list(
                executor.map(
                    evaluate_seed, repeat(scene), repeat(static), repeat(current), range(args.seeds)
                )
            )
            rows = {key: [x for result in results for x in result[key]] for key in results[0]}
            errors, weights = np.array(rows["error"]).T
            shifts, static_weights = np.array(rows["static"]).T
            order = np.argsort(errors)
            half = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
            print(
                f"| {ratio:g} | {np.mean(rows['pieces']):.2f}"
                f" | {100 * np.mean(rows['dropped']):.1f}"
                f" | {100 * np.mean(rows['mixed']):.1f} | {100 * np.mean(rows['correct']):.1f}"
                f" | {np.average(errors, weights=weights):.3f} | {errors[order][half]:.3f}"
                f" | {np.average(shifts, weights=static_weights):.3f}"
                f" | {np.mean(rows['time']):.0f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
