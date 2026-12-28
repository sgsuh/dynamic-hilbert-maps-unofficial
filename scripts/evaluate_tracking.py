"""Evaluate the velocities of tracked objects on the synthetic scene.

Five consecutive frames are incorporated, as before a prediction. The velocities of
the objects seen in the last frame are then compared with those of the simulation.
Unlike ``evaluate_motion.py``, this includes the motion models and their history.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product, repeat
from pathlib import Path

import numpy as np
from evaluate_prediction import N_TRAINING_FRAMES, add_model_arguments, load_models
from scipy.spatial import cKDTree

from dhm.dhm import STATIC, DynamicHilbertMap
from dhm.synthetic import SyntheticScene


def run(scene, models, case):
    """Return rows of (object index, velocity error, number of clusters), one per track."""
    start, seed = case
    static, motion, config = models
    # The classifier has no influence on motion, so it is not trained.
    dynamic = DynamicHilbertMap(replace(static, epochs=0), motion, config)
    scene, rng = replace(scene, seed=seed), np.random.default_rng([seed, start])
    for index in range(start, start + N_TRAINING_FRAMES):
        frame = scene.frame(index)
        dynamic.update(*frame.labelled_points(), scene.dt, rng)
    state = dynamic.accumulated
    distance, nearest = cKDTree(frame.occupied).query(state.clusters.means)
    owners = frame.object_ids[frame.hit][nearest]
    rows = []
    for track, model in state.models.items():
        own = (state.tracks == track) & (state.tracks != STATIC) & (distance < 0.25)
        if own.any():
            owner = np.bincount(owners[own]).argmax()
            error = np.linalg.norm(model.state[3:5] - np.array(scene.objects[owner].velocity))
            rows.append((owner, error, own.sum()))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("configs/synthetic_2d.yaml"))
    parser.add_argument("--speed", type=float, help="override the speed of moving objects, m/s")
    add_model_arguments(parser)
    parser.add_argument("--start-step", type=int, default=4, help="interval of starting frames")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    scene = SyntheticScene.from_yaml(args.scene)
    if args.speed:
        objects = [
            replace(
                box, velocity=tuple(args.speed * np.array(box.velocity) / np.hypot(*box.velocity))
            )
            if box.is_dynamic
            else box
            for box in scene.objects
        ]
        scene = replace(scene, objects=type(scene.objects)(objects))
    starts = range(0, scene.n_frames - N_TRAINING_FRAMES + 1, args.start_step)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    cases = list(product(starts, seeds))
    with ProcessPoolExecutor(args.workers) as executor:
        results = list(executor.map(run, repeat(scene), repeat(load_models(args)), cases))
    rows = np.array([row for result in results for row in result])
    print("| Objects | tracks | median error (m/s) | mean error (m/s) |\n|---|---|---|---|")
    moving = [k for k, box in enumerate(scene.objects) if box.is_dynamic]
    groups = {"moving": moving, "static": np.setdiff1d(range(len(scene.objects)), moving)}
    groups |= {scene.objects[k].name: [k] for k in moving}
    for name, members in groups.items():
        _, errors, sizes = rows[np.isin(rows[:, 0], members)].T
        order = np.argsort(errors)
        half = np.searchsorted(np.cumsum(sizes[order]), sizes.sum() / 2)
        mean = np.average(errors, weights=sizes)
        print(f"| {name} | {len(errors)} | {errors[order][half]:.2f} | {mean:.2f} |")


if __name__ == "__main__":
    main()
