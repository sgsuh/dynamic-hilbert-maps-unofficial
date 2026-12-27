"""Plot simulated scans of a synthetic scene next to the true object outlines."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from dhm.synthetic import SyntheticScene

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
FREE, OCCUPIED = "#257de0", "#f47230"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/synthetic_2d.yaml"))
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 18, 42])
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic_2d.png"))
    args = parser.parse_args()

    scene = SyntheticScene.from_yaml(args.config)
    n = len(args.frames)
    figure, axes = plt.subplots(
        1, n, figsize=(5 * n, 4.6), sharex=True, sharey=True, squeeze=False, layout="constrained"
    )
    for axis, index in zip(axes[0], args.frames, strict=True):
        frame = scene.frame(index)
        axis.scatter(*frame.free.T, s=2, color=FREE, alpha=0.35, linewidths=0, label="Free sample")
        for i, box in enumerate(scene.objects):
            corners = box.corners(frame.time)
            label = "True outline" if i == 0 else None
            axis.add_patch(Polygon(corners, fill=False, edgecolor=INK, linewidth=1, label=label))
            if box.is_dynamic:
                x, y = corners[:, 0].mean(), corners[:, 1].max() + 0.3
                name = box.name.replace("_", " ")
                axis.text(x, y, name, color=INK, ha="center", fontsize=9, clip_on=True)
        axis.scatter(*frame.occupied.T, s=9, color=OCCUPIED, linewidths=0, label="Return", zorder=3)
        axis.plot(*frame.origin, marker="^", color=INK, linestyle="none", label="LiDAR")
        axis.set(title=f"Frame {index} (t = {frame.time:.1f} s)", xlabel="x (m)", aspect="equal")
        axis.set(xlim=(-14, 14), ylim=(-9, 9))
        axis.tick_params(colors=MUTED)
        axis.grid(color=GRID, linewidth=0.5)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("y (m)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    for handle in legend.legend_handles[0:3:2]:  # the two scatter series
        handle.set(sizes=[20], alpha=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=130)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
