"""Plot the occupancy predicted by static maps built from single frames."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon

from dhm.hilbert_map import HilbertMap, StaticMapConfig
from dhm.synthetic import SyntheticScene

INK, MUTED = "#191919", "#666666"
# Diverging map: blue is free, gray is unknown (0.5), orange is occupied.
OCCUPANCY = LinearSegmentedColormap.from_list("occupancy", ["#257de0", "#efefef", "#f47230"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("configs/synthetic_2d.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/static_map.yaml"))
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 18, 42])
    parser.add_argument("--cell", type=float, default=0.05, help="grid spacing in meters")
    parser.add_argument("--output", type=Path, default=Path("outputs/static_map.png"))
    args = parser.parse_args()

    scene = SyntheticScene.from_yaml(args.scene)
    config = StaticMapConfig.from_yaml(args.config)
    x, y = np.arange(-14, 14, args.cell), np.arange(-9, 9, args.cell)
    grid = np.stack(np.meshgrid(x, y), axis=-1)

    n = len(args.frames)
    figure, axes = plt.subplots(
        1, n, figsize=(5 * n, 4.2), sharex=True, sharey=True, squeeze=False, layout="constrained"
    )
    for axis, index in zip(axes[0], args.frames, strict=True):
        frame = scene.frame(index)
        rng = np.random.default_rng(index)
        hilbert_map = HilbertMap.from_points(*frame.labelled_points(), config, rng)
        occupancy = hilbert_map.predict(grid.reshape(-1, 2)).reshape(grid.shape[:2])
        image = axis.pcolormesh(x, y, occupancy, cmap=OCCUPANCY, vmin=0, vmax=1, rasterized=True)
        for box in scene.objects:
            outline = Polygon(box.corners(frame.time), fill=False, edgecolor=INK, linewidth=0.8)
            axis.add_patch(outline)
        axis.plot(*frame.origin, marker="^", color=INK)
        axis.set(title=f"Frame {index} (t = {frame.time:.1f} s)", xlabel="x (m)", aspect="equal")
        axis.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        axis.tick_params(colors=MUTED)
        axis.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("y (m)")
    bar = figure.colorbar(image, ax=axes, shrink=0.8, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0 free", "0.5 unknown", "1 occupied"])
    bar.outline.set_visible(False)
    figure.suptitle("Predicted occupancy; black lines are the true outlines", fontsize=11)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=130)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
