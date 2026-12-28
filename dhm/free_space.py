"""Sampling of free points along sensor rays (not specified by the paper)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FreeSpaceSampling:
    """How free points are placed along each ray (not specified by the paper)."""

    spacing: float
    margin: float

    def __post_init__(self) -> None:
        if self.spacing <= 0 or self.margin < 0:
            raise ValueError("spacing must be positive and margin non-negative")


def sample_free_points(
    origin: np.ndarray,
    directions: np.ndarray,
    ranges: np.ndarray,
    hit: np.ndarray,
    sampling: FreeSpaceSampling,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample points along rays every ``spacing``, with a random offset per ray.

    Returns the points and the index of the beam each one belongs to.
    """
    limits = np.where(hit, ranges - sampling.margin, ranges)
    offsets = rng.uniform(0, sampling.spacing, len(ranges))
    counts = np.maximum(np.ceil((limits - offsets) / sampling.spacing), 0).astype(int)
    beams = np.repeat(np.arange(len(ranges)), counts)
    steps = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    distances = offsets[beams] + steps * sampling.spacing
    return origin + directions[beams] * distances[:, None], beams
