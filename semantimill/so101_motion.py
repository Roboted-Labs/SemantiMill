"""Pure joint-space bounds and interpolation for future SO-101 execution.

This module does not solve Cartesian inverse kinematics and does not communicate
with LeRobot. It only validates and expands a candidate joint-space path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .so101 import FOLLOWER_JOINTS

BODY_JOINTS = FOLLOWER_JOINTS[:-1]


@dataclass(frozen=True, slots=True)
class JointSafetyProfile:
    """Measured local joint ranges and per-command interpolation increments."""

    body_ranges_deg: Mapping[str, tuple[float, float]]
    gripper_range_percent: tuple[float, float]
    max_joint_step_deg: float
    max_gripper_step_percent: float

    def __post_init__(self) -> None:
        ranges = dict(self.body_ranges_deg)
        if set(ranges) != set(BODY_JOINTS):
            raise ValueError("body_ranges_deg must define the five rotary joints exactly")
        for name, (low, high) in ranges.items():
            if (
                isinstance(low, bool)
                or isinstance(high, bool)
                or not isinstance(low, (int, float))
                or not isinstance(high, (int, float))
                or not math.isfinite(low)
                or not math.isfinite(high)
                or low >= high
            ):
                raise ValueError(f"invalid local joint range for {name}")
        low, high = self.gripper_range_percent
        if (
            isinstance(low, bool)
            or isinstance(high, bool)
            or not isinstance(low, (int, float))
            or not isinstance(high, (int, float))
            or not math.isfinite(low)
            or not math.isfinite(high)
            or low < 0
            or high > 100
            or low >= high
        ):
            raise ValueError("gripper range must be an increasing interval within 0..100 percent")
        if (
            isinstance(self.max_joint_step_deg, bool)
            or not isinstance(self.max_joint_step_deg, (int, float))
            or not math.isfinite(self.max_joint_step_deg)
            or self.max_joint_step_deg <= 0
        ):
            raise ValueError("max_joint_step_deg must be finite and positive")
        if (
            isinstance(self.max_gripper_step_percent, bool)
            or not isinstance(self.max_gripper_step_percent, (int, float))
            or not math.isfinite(self.max_gripper_step_percent)
            or self.max_gripper_step_percent <= 0
        ):
            raise ValueError("max_gripper_step_percent must be finite and positive")
        object.__setattr__(self, "body_ranges_deg", ranges)

    def relative_target_limits(self) -> dict[str, float]:
        return {
            **{joint: self.max_joint_step_deg for joint in BODY_JOINTS},
            "gripper": self.max_gripper_step_percent,
        }


def _checked_pose(pose: Mapping[str, float], profile: JointSafetyProfile, *, name: str) -> dict[str, float]:
    if set(pose) != set(FOLLOWER_JOINTS):
        raise ValueError(f"{name} must specify all six SO-101 joint positions")
    checked = {}
    for joint in BODY_JOINTS:
        value = pose[joint]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name}.{joint} must be finite")
        low, high = profile.body_ranges_deg[joint]
        if not low <= value <= high:
            raise ValueError(f"{name}.{joint}={value} is outside the measured range [{low}, {high}]")
        checked[joint] = float(value)
    gripper = pose["gripper"]
    if isinstance(gripper, bool) or not isinstance(gripper, (int, float)) or not math.isfinite(gripper):
        raise ValueError(f"{name}.gripper must be finite")
    low, high = profile.gripper_range_percent
    if not low <= gripper <= high:
        raise ValueError(f"{name}.gripper={gripper} is outside the measured range [{low}, {high}]")
    checked["gripper"] = float(gripper)
    return checked


def plan_joint_segment(
    current: Mapping[str, float],
    target: Mapping[str, float],
    profile: JointSafetyProfile,
) -> tuple[dict[str, float], ...]:
    """Interpolate one full joint pose so each step stays within local caps."""

    start = _checked_pose(current, profile, name="current")
    finish = _checked_pose(target, profile, name="target")
    step_count = 1
    for joint in BODY_JOINTS:
        step_count = max(
            step_count,
            math.ceil(abs(finish[joint] - start[joint]) / profile.max_joint_step_deg),
        )
    step_count = max(
        step_count,
        math.ceil(
            abs(finish["gripper"] - start["gripper"])
            / profile.max_gripper_step_percent
        ),
    )
    return tuple(
        {
            joint: start[joint] + (finish[joint] - start[joint]) * index / step_count
            for joint in FOLLOWER_JOINTS
        }
        for index in range(1, step_count + 1)
    )


def plan_joint_path(
    current: Mapping[str, float],
    targets: Sequence[Mapping[str, float]],
    profile: JointSafetyProfile,
) -> tuple[dict[str, float], ...]:
    """Expand a sequence of IK-produced poses into bounded joint increments."""

    cursor = _checked_pose(current, profile, name="current")
    path: list[dict[str, float]] = []
    for index, target in enumerate(targets):
        segment = plan_joint_segment(cursor, target, profile)
        if not segment:
            raise ValueError(f"joint target {index} produced an empty segment")
        path.extend(segment)
        cursor = segment[-1]
    return tuple(path)


def lerobot_action(pose: Mapping[str, float]) -> dict[str, float]:
    """Format a complete finite pose using LeRobot's joint action keys."""

    if set(pose) != set(FOLLOWER_JOINTS):
        raise ValueError("pose must specify all six SO-101 follower joints")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in pose.values()):
        raise ValueError("all joint targets must be finite numbers")
    return {f"{joint}.pos": float(pose[joint]) for joint in FOLLOWER_JOINTS}
