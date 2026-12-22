"""Provider factory."""

from __future__ import annotations

from classroom_monitor.head_pose.base import HeadOrientationProvider
from classroom_monitor.head_pose.heuristic import PoseHeuristicHeadOrientationProvider
from classroom_monitor.head_pose.sixdrepnet_provider import SixDRepNetHeadOrientationProvider


def create_head_pose_provider(
    provider_name: str = "pose_heuristic",
    **kwargs,
) -> HeadOrientationProvider:
    """Factory helper to instantiate the requested HeadOrientationProvider."""
    name_norm = provider_name.lower().replace("-", "_")
    if name_norm in ("sixdrepnet", "6drepnet", "sixd"):
        return SixDRepNetHeadOrientationProvider(**kwargs)
    return PoseHeuristicHeadOrientationProvider(**kwargs)
