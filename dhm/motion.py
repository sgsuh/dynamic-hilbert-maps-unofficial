"""Motion estimation between two consecutive sets of occupied clusters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from dhm.association import NO_MATCH, Association, associate_objects, segment_objects
from dhm.motion_model import MotionModelConfig
from dhm.registration import IcpConfig, RigidTransform, sparse_icp


@dataclass(frozen=True)
class MotionConfig:
    """Parameters of motion estimation; see ``configs/motion.yaml``."""

    link_distance_ratio: float
    min_clusters: int
    association_distance: float
    icp: IcpConfig
    motion_model: MotionModelConfig
    rotate_centers: bool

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


def estimate_motion(
    source_means: np.ndarray,
    source_objects: np.ndarray,
    target_means: np.ndarray,
    target_objects: np.ndarray,
    config: MotionConfig,
) -> tuple[Association, list[RigidTransform | None]]:
    """Associate objects and align each matched pair; unmatched ones give ``None``."""
    association = associate_objects(
        source_means, source_objects, target_means, target_objects, config.association_distance
    )
    transforms = [
        None
        if target == NO_MATCH
        else sparse_icp(
            source_means[source_objects == source],
            target_means[target_objects == target],
            config.icp,
        )
        for source, target in enumerate(association.target)
    ]
    return association, transforms
