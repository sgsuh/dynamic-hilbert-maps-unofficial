"""Measure how long the stages of a map update take.

Five consecutive frames are incorporated, one process at a time. Run nothing else on
the machine meanwhile, since parallel runs slow each other down. Loading data and
compiling are not included.
"""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from evaluate_prediction import N_TRAINING_FRAMES, add_model_arguments, load_models

import dhm.dhm
from dhm.dhm import AccumulatedMap, DynamicHilbertMap
from dhm.kitti import KittiConfig, KittiSequence
from dhm.synthetic import SyntheticScene

STAGES = {
    "clustering": (dhm.dhm, "extract_hinges"),
    "matching and ICP": (DynamicHilbertMap, "_match"),
    "propagation": (AccumulatedMap, "advance"),
    "adding hinges": (DynamicHilbertMap, "_add_hinges"),
    "features": (AccumulatedMap, "features"),
    "SGD": (dhm.dhm, "train_sgd"),
}


def record_time(owner, name: str, stage: str, times: dict[str, float]) -> None:
    """Replace a function by one that adds its duration to ``times[stage]``."""
    original = getattr(owner, name)

    def timed(*args, **kwargs):
        begin = time.perf_counter()
        result = original(*args, **kwargs)
        times[stage] += time.perf_counter() - begin
        return result

    setattr(owner, name, timed)


def load_frames(args: argparse.Namespace) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Return points, labels, and the time since the previous frame, for each frame."""
    indices = range(args.start, args.start + N_TRAINING_FRAMES)
    if args.drive is None:
        scene = SyntheticScene.from_yaml(args.scene)
        return [(*scene.frame(index).labelled_points(), scene.dt) for index in indices]
    sequence = KittiSequence(args.root, args.date, args.drive, KittiConfig.from_yaml(args.kitti))
    return [
        (
            *sequence.split(index, 0.2)[0].labelled_points(),
            sequence.times[index] - sequence.times[max(index - 1, 0)],
        )
        for index in indices
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", help="KITTI drive; the synthetic scene if omitted")
    parser.add_argument("--scene", type=Path, default=Path("configs/synthetic_2d.yaml"))
    parser.add_argument("--root", type=Path, default=Path("data/kitti/raw"))
    parser.add_argument("--date", default="2011_09_26")
    parser.add_argument("--kitti", type=Path, default=Path("configs/kitti.yaml"))
    parser.add_argument("--start", type=int, default=0, help="first frame")
    parser.add_argument("--repeats", type=int, default=3)
    add_model_arguments(parser)
    args = parser.parse_args()

    models, frames = load_models(args), load_frames(args)
    # The first training compiles the SGD loop, which is not part of the update time.
    points, labels, dt = frames[0]
    DynamicHilbertMap(*models).update(points[::100], labels[::100], dt, np.random.default_rng(0))
    times = defaultdict(float)
    for stage, (owner, name) in STAGES.items():
        record_time(owner, name, stage, times)
    rows = []
    for _ in range(args.repeats):
        dynamic, rng = DynamicHilbertMap(*models), np.random.default_rng(0)
        for points, labels, dt in frames:
            times.clear()
            begin = time.perf_counter()
            dynamic.update(points, labels, dt, rng)
            total = time.perf_counter() - begin
            stages = [times[stage] for stage in STAGES]
            rows.append([*stages, total - sum(stages), total])
    rows = 1000 * np.median(np.reshape(rows, (args.repeats, len(frames), -1)), axis=0)
    print(f"{len(points)} points in the last frame, {len(dynamic.accumulated.clusters)} hinges\n")
    print("| ms, median | " + " | ".join(f"frame {k + 1}" for k in range(len(frames))) + " |")
    print("|---" * (len(frames) + 1) + "|")
    for name, row in zip([*STAGES, "other", "total"], rows.T, strict=True):
        print(f"| {name} | " + " | ".join(f"{value:.0f}" for value in row) + " |")


if __name__ == "__main__":
    main()
