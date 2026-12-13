"""Offline SO-101 inverse-kinematics bridge for V2 pick/place plans.

This module consumes a dry-run plan and an explicitly local calibration file,
then returns candidate LeRobot joint targets. It never opens a camera or serial
port and never sends an action to a robot.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .grasp_planning import GripperState, WaypointStage
from .shape_sorting import Shape
from .so101 import FOLLOWER_JOINTS
from .so101_motion import JointSafetyProfile, lerobot_action

BODY_JOINTS = FOLLOWER_JOINTS[:-1]
ARM_JOINTS = BODY_JOINTS[:-1]
MAX_IK_POSITION_RESIDUAL_MM = 4.0


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class JointCommandCalibration:
    """Measured map from one MJCF joint angle to one LeRobot degree value."""

    direction: int
    offset_deg: float
    command_range_deg: tuple[float, float]

    def __post_init__(self) -> None:
        if isinstance(self.direction, bool) or not isinstance(self.direction, int) or self.direction not in (-1, 1):
            raise ValueError("joint direction must be -1 or 1")
        offset = _number(self.offset_deg, "joint offset_deg")
        low, high = self.command_range_deg
        low, high = _number(low, "joint command minimum"), _number(high, "joint command maximum")
        if low >= high:
            raise ValueError("joint command range must be increasing")
        object.__setattr__(self, "offset_deg", offset)
        object.__setattr__(self, "command_range_deg", (low, high))

    def map_radians(self, value_rad: float, *, joint: str) -> float:
        result = self.direction * math.degrees(_number(value_rad, f"{joint} model angle")) + self.offset_deg
        low, high = self.command_range_deg
        if not low <= result <= high:
            raise ValueError(
                f"{joint} maps to {result:.3f} degrees outside its local calibrated range [{low}, {high}]"
            )
        return result


@dataclass(frozen=True, slots=True)
class GripperEndpoint:
    """A calibrated simulator angle and LeRobot gripper percentage pair."""

    model_rad: float
    lerobot_percent: float

    def __post_init__(self) -> None:
        model_rad = _number(self.model_rad, "gripper model_rad")
        percent = _number(self.lerobot_percent, "gripper lerobot_percent")
        if not 0.0 <= percent <= 100.0:
            raise ValueError("LeRobot gripper percentage must be within 0..100")
        object.__setattr__(self, "model_rad", model_rad)
        object.__setattr__(self, "lerobot_percent", percent)


@dataclass(frozen=True, slots=True)
class JawYawCalibration:
    """Measured planar jaw-yaw to MJCF wrist-roll mapping."""

    direction: int
    offset_rad: float

    def __post_init__(self) -> None:
        if isinstance(self.direction, bool) or not isinstance(self.direction, int) or self.direction not in (-1, 1):
            raise ValueError("jaw-yaw direction must be -1 or 1")
        object.__setattr__(self, "offset_rad", _number(self.offset_rad, "jaw-yaw offset_rad"))

    def to_wrist_roll_rad(self, jaw_yaw_deg: float) -> float:
        return self.direction * math.radians(_number(jaw_yaw_deg, "jaw_yaw_deg")) + self.offset_rad


@dataclass(frozen=True, slots=True)
class SO101KinematicsProfile:
    """Local mapping and safety values; populate only from measured calibration."""

    joint_mappings: Mapping[str, JointCommandCalibration]
    jaw_yaw: JawYawCalibration
    gripper_open: GripperEndpoint
    gripper_closed_by_shape: Mapping[Shape, GripperEndpoint]
    max_joint_step_deg: float
    max_gripper_step_percent: float

    def __post_init__(self) -> None:
        if set(self.joint_mappings) != set(BODY_JOINTS):
            raise ValueError("joint_mappings must define all five arm joints exactly")
        if set(self.gripper_closed_by_shape) != set(Shape):
            raise ValueError("gripper_closed_by_shape must define circle, square, and triangle")
        max_joint_step = _number(self.max_joint_step_deg, "max_joint_step_deg")
        max_gripper_step = _number(self.max_gripper_step_percent, "max_gripper_step_percent")
        if max_joint_step <= 0 or max_gripper_step <= 0:
            raise ValueError("joint and gripper step limits must be positive")
        object.__setattr__(self, "joint_mappings", dict(self.joint_mappings))
        object.__setattr__(self, "gripper_closed_by_shape", dict(self.gripper_closed_by_shape))
        object.__setattr__(self, "max_joint_step_deg", max_joint_step)
        object.__setattr__(self, "max_gripper_step_percent", max_gripper_step)

    @property
    def safety(self) -> JointSafetyProfile:
        return JointSafetyProfile(
            body_ranges_deg={joint: self.joint_mappings[joint].command_range_deg for joint in BODY_JOINTS},
            gripper_range_percent=(0.0, 100.0),
            max_joint_step_deg=self.max_joint_step_deg,
            max_gripper_step_percent=self.max_gripper_step_percent,
        )

    def gripper_endpoint(self, state: GripperState, shape: Shape) -> GripperEndpoint:
        return self.gripper_open if state is GripperState.OPEN else self.gripper_closed_by_shape[shape]


def load_kinematics_profile(path: Path) -> SO101KinematicsProfile:
    """Load the explicitly selected private calibration JSON."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read SO-101 kinematics calibration: {exc}") from exc
    if (
        not isinstance(raw, dict)
        or isinstance(raw.get("schema_version"), bool)
        or raw.get("schema_version") != 1
    ):
        raise ValueError("kinematics calibration schema_version must be 1")

    raw_joints = raw.get("joint_mappings")
    if not isinstance(raw_joints, dict) or set(raw_joints) != set(BODY_JOINTS):
        raise ValueError("joint_mappings must define all five arm joints exactly")
    joints = {}
    for name, values in raw_joints.items():
        if not isinstance(values, dict):
            raise ValueError(f"joint_mappings.{name} must be an object")
        command_range = values.get("command_range_deg")
        if not isinstance(command_range, list) or len(command_range) != 2:
            raise ValueError(f"joint_mappings.{name}.command_range_deg must have two measured limits")
        direction = values.get("direction")
        if isinstance(direction, bool) or not isinstance(direction, int) or direction not in (-1, 1):
            raise ValueError(f"joint_mappings.{name}.direction must be measured as -1 or 1")
        joints[name] = JointCommandCalibration(
            direction=direction,
            offset_deg=_number(values.get("offset_deg"), f"joint_mappings.{name}.offset_deg"),
            command_range_deg=(
                _number(command_range[0], f"joint_mappings.{name}.command_range_deg[0]"),
                _number(command_range[1], f"joint_mappings.{name}.command_range_deg[1]"),
            ),
        )

    raw_yaw = raw.get("jaw_yaw_to_wrist_roll")
    if not isinstance(raw_yaw, dict):
        raise ValueError("jaw_yaw_to_wrist_roll must be a measured mapping object")
    yaw_direction = raw_yaw.get("direction")
    if isinstance(yaw_direction, bool) or not isinstance(yaw_direction, int) or yaw_direction not in (-1, 1):
        raise ValueError("jaw_yaw_to_wrist_roll.direction must be measured as -1 or 1")

    raw_gripper = raw.get("gripper")
    if not isinstance(raw_gripper, dict):
        raise ValueError("gripper must contain measured open and closed mappings")

    def endpoint(values: Any, name: str) -> GripperEndpoint:
        if not isinstance(values, dict):
            raise ValueError(f"{name} must be an object")
        return GripperEndpoint(
            model_rad=_number(values.get("model_rad"), f"{name}.model_rad"),
            lerobot_percent=_number(values.get("lerobot_percent"), f"{name}.lerobot_percent"),
        )

    raw_closed = raw_gripper.get("closed_by_shape")
    if not isinstance(raw_closed, dict) or set(raw_closed) != {shape.value for shape in Shape}:
        raise ValueError("gripper.closed_by_shape must define circle, square, and triangle")
    try:
        closed = {Shape(name): endpoint(values, f"gripper.closed_by_shape.{name}") for name, values in raw_closed.items()}
    except ValueError:
        raise
    return SO101KinematicsProfile(
        joint_mappings=joints,
        jaw_yaw=JawYawCalibration(
            direction=yaw_direction,
            offset_rad=_number(raw_yaw.get("offset_rad"), "jaw_yaw_to_wrist_roll.offset_rad"),
        ),
        gripper_open=endpoint(raw_gripper.get("open"), "gripper.open"),
        gripper_closed_by_shape=closed,
        max_joint_step_deg=_number(raw.get("max_joint_step_deg"), "max_joint_step_deg"),
        max_gripper_step_percent=_number(raw.get("max_gripper_step_percent"), "max_gripper_step_percent"),
    )


@dataclass(frozen=True, slots=True)
class SolvedWaypoint:
    stage: WaypointStage
    pose: Mapping[str, float]
    ik_position_residual_mm: float
    tool_tilt_residual: float
    iterations: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "candidate_joint_target": lerobot_action(self.pose),
            "ik_position_residual_mm": round(self.ik_position_residual_mm, 3),
            "tool_tilt_residual": round(self.tool_tilt_residual, 5),
            "iterations": self.iterations,
        }


def solve_plan_kinematics(plan: Mapping[str, Any], scene_path: Path, calibration: SO101KinematicsProfile) -> tuple[SolvedWaypoint, ...]:
    """Solve every plan waypoint into candidate joint actions without robot I/O."""

    try:
        import mujoco
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("SO-101 waypoint IK needs the optional MuJoCo dependency") from exc
    raw_plan = plan.get("plan") if isinstance(plan.get("plan"), dict) else plan
    try:
        shape = Shape(raw_plan["target_shape"])
        raw_waypoints = raw_plan["waypoints"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("plan must contain target_shape and waypoints from semantimill-v2-plan") from exc
    if not isinstance(raw_waypoints, list) or not raw_waypoints:
        raise ValueError("plan waypoints must be a non-empty array")
    scene_path = scene_path.expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"SO-101 MuJoCo scene not found: {scene_path}")

    from .mujoco_baseline import _TipMidpointIK

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    controller = _TipMidpointIK(mujoco, model, data)
    results = []
    for index, raw_waypoint in enumerate(raw_waypoints):
        if not isinstance(raw_waypoint, dict):
            raise ValueError(f"waypoints[{index}] must be an object")
        try:
            stage = WaypointStage(raw_waypoint["stage"])
            xyz_mm = raw_waypoint["contact_center_robot_mm"]
            yaw_deg = _number(raw_waypoint["jaw_yaw_robot_deg"], f"waypoints[{index}].jaw_yaw_robot_deg")
            gripper_state = GripperState(raw_waypoint["gripper"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"waypoints[{index}] is malformed") from exc
        if not isinstance(xyz_mm, list) or len(xyz_mm) != 3:
            raise ValueError(f"waypoints[{index}].contact_center_robot_mm must contain x, y, z")
        target_m = tuple(_number(value, f"waypoints[{index}].contact_center_robot_mm") / 1000.0 for value in xyz_mm)
        endpoint = calibration.gripper_endpoint(gripper_state, shape)
        wrist_roll_rad = calibration.jaw_yaw.to_wrist_roll_rad(yaw_deg)
        for joint_name, command in (("wrist_roll", wrist_roll_rad), ("gripper", endpoint.model_rad)):
            joint_id = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            )
            if joint_id < 0:
                raise ValueError(f"SO-101 MuJoCo model is missing joint {joint_name!r}")
            lower, upper = (float(value) for value in model.jnt_range[joint_id])
            if not lower <= command <= upper:
                raise ValueError(
                    f"{stage.value} {joint_name} model target {command:.4f} rad is outside "
                    f"the scene range [{lower:.4f}, {upper:.4f}]"
                )
        qpos, position_error_m, tilt_error, iterations = controller.solve(
            np.asarray(target_m, dtype=float),
            gripper_rad=endpoint.model_rad,
            wrist_roll_rad=wrist_roll_rad,
        )
        residual_mm = float(position_error_m) * 1000.0
        if residual_mm > MAX_IK_POSITION_RESIDUAL_MM:
            raise ValueError(
                f"{stage.value} waypoint is not reachable in the model: IK position residual {residual_mm:.2f} mm"
            )
        pose = {}
        for name, qpos_rad in zip(ARM_JOINTS, qpos, strict=True):
            pose[name] = calibration.joint_mappings[name].map_radians(float(qpos_rad), joint=name)
        pose["wrist_roll"] = calibration.joint_mappings["wrist_roll"].map_radians(
            wrist_roll_rad, joint="wrist_roll"
        )
        pose["gripper"] = endpoint.lerobot_percent
        try:
            # This verifies all returned values are inside the per-installation
            # command ranges. It does not create a timed or collision-checked path.
            from .so101_motion import plan_joint_path

            plan_joint_path(pose, (), calibration.safety)
        except ValueError as exc:
            raise ValueError(f"{stage.value} target rejected by local safety profile: {exc}") from exc
        results.append(
            SolvedWaypoint(
                stage=stage,
                pose=pose,
                ik_position_residual_mm=residual_mm,
                tool_tilt_residual=float(tilt_error),
                iterations=int(iterations),
            )
        )
    return tuple(results)


def _load_plan(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read dry-run plan: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("dry-run plan JSON must be an object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Solve a saved V2 plan with the external SO-101 MuJoCo model and local joint calibration. "
            "Outputs dry-run joint targets only; no camera or robot I/O."
        )
    )
    parser.add_argument("plan", type=Path, help="JSON emitted by semantimill-v2-plan")
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 Menagerie scene.xml")
    parser.add_argument("--calibration", type=Path, required=True, help="private measured kinematics JSON")
    args = parser.parse_args(argv)
    try:
        plan = _load_plan(args.plan)
        calibration = load_kinematics_profile(args.calibration)
        waypoints = solve_plan_kinematics(plan, args.scene, calibration)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "rejected", "reason": str(exc)}, indent=2), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "schema_version": 1,
                "status": "kinematics_dry_run_only",
                "evidence": "external MuJoCo model and explicitly selected local calibration; no camera or robot I/O",
                "plan_task_id": plan.get("plan", plan).get("task_id"),
                "waypoints": [waypoint.as_dict() for waypoint in waypoints],
                "limitations": [
                    "No current joint observation was used to build an interpolated trajectory.",
                    "No full-arm collision or contact-path check was performed.",
                    "The calibration mapping must be measured for this specific arm and camera/tool setup.",
                    "No joint target was sent to LeRobot or hardware.",
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
