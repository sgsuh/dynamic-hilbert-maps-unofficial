"""Motion estimation between two consecutive sets of occupied clusters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from dhm.association import (
    NO_MATCH,
    Association,
    associate_objects,
    group_objects,
    segment_objects,
)
from dhm.motion_model import MotionModelConfig
from dhm.registration import IcpConfig, RigidTransform, sparse_icp


@dataclass(frozen=True)
class MotionConfig:
    """Parameters of motion estimation; see ``configs/motion.yaml``."""

    link_distance_ratio: float
    min_clusters: int
    association_distance: float
    matching: str
    moving_share: float | None
    moving_history: int
    icp: IcpConfig
    motion_model: MotionModelConfig
    rotate_centers: bool

    def __post_init__(self) -> None:
        if self.matching not in ("closest", "grouped"):
            raise ValueError("matching must be 'closest' or 'grouped'")
        if self.moving_share is not None and not 0 < self.moving_share <= 1:
            raise ValueError("moving_share must be in (0, 1]")
        if self.moving_history < 1:
            raise ValueError("moving_history must be at least 1")

    @classmethod
    def from_yaml(cls, path: str | Path) -> MotionConfig:
        with open(path, encoding="utf-8") as file:
            config = yaml.safe_load(file)
        icp = IcpConfig(**config.pop("icp"))
        motion_model = MotionModelConfig(**config.pop("motion_model"))
        return cls(icp=icp, motion_model=motion_model, **config)

    def segment(self, means: np.ndarray, cluster_resolution: float) -> np.ndarray:
        link_distance = self.link_distance_ratio * cluster_resolution
        return segment_objects(means, link_distance, self.min_clusters)


@dataclass(frozen=True)
class MotionEvidence:
    """Clusters of numbered objects, and whether each one is contradicted.

    See :func:`dhm.association.contradicted`.
    """

    objects: np.ndarray
    contradicted: np.ndarray

    def share(self, members: np.ndarray) -> float:
        """Return the contradicted share of the clusters of some objects."""
        own = np.isin(self.objects, members)
        return float(self.contradicted[own].mean()) if own.any() else 0.0


def estimate_motion(
    source_means: np.ndarray,
    source_objects: np.ndarray,
    target_means: np.ndarray,
    target_objects: np.ndarray,
    config: MotionConfig,
    evidence: tuple[list[MotionEvidence], list[MotionEvidence]] | None = None,
) -> tuple[Association, list[RigidTransform | None]]:
    """Associate objects and align each matched pair; unmatched ones give ``None``.

    ``evidence`` is needed for ``moving_share`` only. It holds what other frames
    show about the places of the source objects and of the target objects. A group
    stays at rest unless one of these comparisons contradicts enough clusters.
    """
    association = associate_objects(
        source_means, source_objects, target_means, target_objects, config.association_distance
    )
    matched = np.flatnonzero(association.target != NO_MATCH)
    if config.matching == "grouped":
        backward = associate_objects(
            target_means, target_objects, source_means, source_objects, config.association_distance
        )
        source_groups, target_groups = group_objects(association, backward)
    else:
        # Every matched object is a group of its own, aligned with its target.
        source_groups, target_groups = np.arange(len(association.target)), None

    if config.moving_share is not None and evidence is None:
        raise ValueError("moving_share needs evidence of motion")

    transforms: list[RigidTransform | None] = [None] * len(association.target)
    for group in np.unique(source_groups[matched]):
        members = np.flatnonzero(source_groups == group)
        targets = (
            association.target[members]
            if target_groups is None
            else np.flatnonzero(target_groups == group)
        )
        source = np.isin(source_objects, members)
        target = np.isin(target_objects, targets)
        moves = config.moving_share is None or any(
            item.share(own) >= config.moving_share
            for items, own in zip(evidence, (members, targets), strict=True)
            for item in items
        )
        if not moves:
            transform = RigidTransform.identity(source_means.shape[1])
        else:
            transform = sparse_icp(source_means[source], target_means[target], config.icp)
        for member in members:
            if association.target[member] != NO_MATCH:
                transforms[member] = transform
    return association, transforms
