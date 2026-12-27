"""Measure motion prediction error, location uncertainty, and weight decay.

As in the paper's prediction experiments, each vehicle is tracked over five
frames and then predicted without new data. All frames in which the vehicle can
be followed are used as starting points. Values are medians over the tracks:

- displacement error: how far the clusters of the first frame end up from where
  the vehicle's true motion would have taken them
- location std: square root of the largest eigenvalue of the positional P
- rho: the decay factor of that step, median over the clusters
- weight left: product of the factors of all steps since the first frame
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dhm.association import NO_MATCH
from dhm.clustering import Clusters, quick_means
from dhm.hilbert_map import StaticMapConfig
from dhm.motion import MotionConfig, estimate_motion
from dhm.motion_model import MotionModel, PlanarMotion
from dhm.propagation import decay_factors, location_covariance, propagate_clusters
from dhm.synthetic import SyntheticScene

N_TRACKING_FRAMES = 5


def find_tracks(scene: SyntheticScene, static: StaticMapConfig, motion: MotionConfig, seed: int):
    """Return (true motion per frame, first clusters, ICP motions) for each track."""
    scene = replace(scene, seed=seed)
    resolution = static.cluster_resolution
    frames = []
    for index in range(scene.n_frames):
        frame = scene.frame(index)
        found = quick_means(
            frame.occupied,
            static.inner_radius_ratio * resolution,
            static.outer_radius_ratio * resolution,
            static.min_points,
            np.random.default_rng([seed, index]),
        )
        clusters = Clusters(found.means, found.covariances + static.min_std**2 * np.eye(2))
        truth = frame.object_ids[frame.hit][cKDTree(frame.occupied).query(clusters.means)[1]]
        frames.append((clusters, motion.segment(clusters.means, resolution), truth))

    steps = [
        estimate_motion(a[0].means, a[1], b[0].means, b[1], motion)
        for a, b in zip(frames[:-1], frames[1:], strict=True)
    ]
    tracks = []
    for start in range(scene.n_frames - N_TRACKING_FRAMES + 1):
        clusters, labels, truth = frames[start]
        for vehicle, box in enumerate(scene.objects):
            segments = labels[(truth == vehicle) & (labels >= 0)]
            if not box.is_dynamic or len(segments) == 0:
                continue
            segment = first = np.bincount(segments).argmax()
            motions = []
            for index in range(start, start + N_TRACKING_FRAMES - 1):
                association, transforms = steps[index]
                if association.target[segment] == NO_MATCH:
                    break
                means, own = frames[index][0].means, frames[index][1] == segment
                shift = transforms[segment].displacement(means[own].mean(axis=0))
                motions.append(PlanarMotion(shift, transforms[segment].yaw))
                segment = association.target[segment]
            else:
                own = labels == first
                members = Clusters(clusters.means[own], clusters.covariances[own])
                tracks.append((np.array(box.velocity) * scene.dt, members, motions))
    return tracks


def run_track(track, motion: MotionConfig, dt: float, resolution: float, horizon: int):
    """Return one row of measurements per prediction step, from 0 to ``horizon``.

    ``dt`` is the time step given to the filter; ``track`` holds the true motion
    per frame.
    """
    frame_motion, clusters, motions = track
    first = clusters.means
    model, weights = MotionModel.from_clusters(clusters), np.ones(len(clusters))
    rows = []
    for index, measured in enumerate([*motions, *[None] * horizon], start=1):
        model, applied = model.step(measured, dt, resolution, motion.motion_model)
        clusters, weights = propagate_clusters(
            clusters, weights, applied, model, motion.rotate_centers
        )
        if index >= len(motions):
            moved = (clusters.means - first).mean(axis=0)
            error = np.linalg.norm(moved - frame_motion * index)
            spread = np.linalg.eigvalsh(location_covariance(model, 2))[-1] ** 0.5
            rho = np.median(decay_factors(clusters.covariances, model))
            rows.append([error, spread, rho, np.median(weights)])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("configs/synthetic_2d.yaml"))
    parser.add_argument("--static", type=Path, default=Path("configs/static_map.yaml"))
    parser.add_argument("--motion", type=Path, default=Path("configs/motion.yaml"))
    parser.add_argument("--link-ratio", type=float, help="override link_distance_ratio")
    parser.add_argument(
        "--noise", type=float, nargs="+", help="values of Q = R to compare (default: r_c)"
    )
    parser.add_argument(
        "--time-step", type=float, help="dt given to the filter (default: seconds per frame)"
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[0, 1, 3, 5, 8, 10])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    scene = SyntheticScene.from_yaml(args.scene)
    static = StaticMapConfig.from_yaml(args.static)
    motion = MotionConfig.from_yaml(args.motion)
    if args.link_ratio:
        motion = replace(motion, link_distance_ratio=args.link_ratio)
    dt = args.time_step or scene.dt
    with ProcessPoolExecutor(args.workers) as executor:
        futures = [
            executor.submit(find_tracks, scene, static, motion, seed) for seed in range(args.seeds)
        ]
        tracks = [track for future in futures for track in future.result()]
    print(
        f"{len(tracks)} tracks, link distance = {motion.link_distance_ratio:g} r_c, dt = {dt:g}\n"
    )
    print("| observation | Q = R | t* | displacement error (m) | location std (m) | rho | left |")
    print("|---" * 7 + "|")
    noises = args.noise or [static.cluster_resolution]
    for noise, observation in product(noises, ("velocity", "position")):
        model = replace(
            motion.motion_model,
            observation=observation,
            process_noise=noise,
            observation_noise=noise,
        )
        current = replace(motion, motion_model=model)
        results = [
            run_track(track, current, dt, static.cluster_resolution, max(args.horizons))
            for track in tracks
        ]
        medians = np.median(results, axis=0)
        for horizon in args.horizons:
            error, spread, rho, left = medians[horizon]
            print(
                f"| {observation} | {noise:g} | {horizon} | {error:.3f} | {spread:.2f}"
                f" | {rho:.1e} | {left:.1e} |"
            )


if __name__ == "__main__":
    main()
