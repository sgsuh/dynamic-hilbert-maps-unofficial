"""Plot KITTI scans from above to check ground removal, labels, and ego-motion."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from dhm.kitti import KittiConfig, KittiSequence, invert_transform, transform_points

INK, MUTED = "#191919", "#666666"
GROUND, OCCUPIED, LABEL = "#d5d5d5", "#257de0", "#f47230"


def box_corners(tracklet, frame: int) -> np.ndarray:
    """Return the box outline from above in the LiDAR frame, shape (4, 2)."""
    step = frame - tracklet.first_frame
    c, s = np.cos(tracklet.yaws[step]), np.sin(tracklet.yaws[step])
    corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * np.array(tracklet.size[:2]) / 2
    return corners @ np.array([[c, s], [-s, c]]) + tracklet.positions[step, :2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/kitti/raw"))
    parser.add_argument("--date", default="2011_09_26")
    parser.add_argument("--drives", nargs="+", default=["0017", "0005"])
    parser.add_argument("--config", type=Path, default=Path("configs/kitti.yaml"))
    parser.add_argument("--frame", type=int, default=20, help="scan shown on the left")
    parser.add_argument("--span", type=int, default=30, help="scans accumulated on the right")
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("outputs/kitti.png"))
    args = parser.parse_args()

    config = KittiConfig.from_yaml(args.config)
    n = len(args.drives)
    figure, axes = plt.subplots(n, 3, figsize=(16, 5.4 * n), squeeze=False, layout="constrained")
    for row, drive in zip(axes, args.drives, strict=True):
        sequence = KittiSequence(args.root, args.date, drive, config)
        frame = sequence.frame(args.frame)
        to_lidar = invert_transform(frame.pose)
        for points, color, label in (
            (frame.ground, GROUND, "removed as ground"),
            (frame.occupied, OCCUPIED, "occupied"),
        ):
            local = transform_points(to_lidar, points)
            row[0].scatter(local[:, 0], local[:, 1], s=0.3, color=color, lw=0, label=label)
        boxes = [t for t in sequence.tracklets() if t.is_labelled(args.frame)]
        for index, box in enumerate(boxes):
            corners = box_corners(box, args.frame)
            name = "label" if index == 0 else None
            row[0].add_patch(Polygon(corners, fill=False, edgecolor=LABEL, lw=1.5, label=name))
        row[0].set_title(f"Drive {drive}, scan {args.frame}", color=INK)
        row[0].legend(loc="lower left", markerscale=15, fontsize=8)

        wanted = set(range(args.frame, args.frame + args.span + 1, args.step))
        frames = [sequence.frame(index) for index in sequence.frames if index in wanted]
        for scan in frames:
            aligned = transform_points(to_lidar, scan.occupied)
            raw = transform_points(invert_transform(scan.pose), scan.occupied)
            for axis, points in ((row[1], raw), (row[2], aligned)):
                axis.scatter(points[:, 0], points[:, 1], s=0.15, color=OCCUPIED, lw=0)
        row[1].set_title(f"{len(frames)} scans, no ego-motion compensation", color=INK)
        row[2].set_title(f"{len(frames)} scans, with compensation", color=INK)
        for axis in row:
            axis.set(xlim=(-40, 40), ylim=(-40, 40), aspect="equal", xlabel="x (m)", ylabel="y (m)")
            axis.tick_params(colors=MUTED)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=110)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
