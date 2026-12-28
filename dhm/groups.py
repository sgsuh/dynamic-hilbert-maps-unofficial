"""Computations on many small sets of points at once."""

from __future__ import annotations

import numpy as np


class PointGroups:
    """Consecutive groups of rows in an array of points, such as one group per object.

    Matrix products are computed together for neighboring groups of equal size, so
    sorting the groups by size saves time. Every result is bit for bit the same as for
    the group alone.
    """

    def __init__(self, sizes: np.ndarray) -> None:
        self.sizes = np.asarray(sizes)
        if len(self.sizes) == 0 or self.sizes.min() == 0:
            raise ValueError("point sets must be non-empty")
        self.starts = np.cumsum(self.sizes) - self.sizes
        self.owners = np.repeat(np.arange(len(self.sizes)), self.sizes)
        bounds = np.flatnonzero(np.diff(self.sizes)) + 1
        self._blocks = []  # groups, rows, and shape of each run of equal sizes
        for first, last in zip([0, *bounds], [*bounds, len(self.sizes)], strict=True):
            start, size = self.starts[first], self.sizes[first]
            rows = slice(start, start + (last - first) * size)
            self._blocks.append((slice(first, last), rows, (last - first, size, -1)))

    def mean(self, points: np.ndarray) -> np.ndarray:
        # bincount adds in order, as np.mean does for the rows of one group; reduceat does not.
        sums = [np.bincount(self.owners, column) for column in points.T]
        return np.stack(sums, axis=1) / self.sizes[:, None]

    def products(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return ``left.T @ right`` for every group."""
        result = np.empty((len(self.sizes), left.shape[1], right.shape[1]))
        for groups, rows, shape in self._blocks:
            result[groups] = left[rows].reshape(shape).mT @ right[rows].reshape(shape)
        return result

    def transform(
        self, points: np.ndarray, rotations: np.ndarray, translations: np.ndarray
    ) -> np.ndarray:
        """Apply the transform of its group to each point."""
        result = np.empty_like(points)
        for groups, rows, shape in self._blocks:
            np.matmul(
                points[rows].reshape(shape),
                rotations[groups].mT,
                out=result[rows].reshape(shape),
            )
        return result + translations[self.owners]
