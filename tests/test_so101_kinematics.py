"""No-device checks for the local-calibration SO-101 IK boundary."""

from __future__ import annotations

import json
import importlib.util
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from semantimill.shape_sorting import Shape
from semantimill.so101 import FOLLOWER_JOINTS
from semantimill.so101_kinematics import (
    GripperEndpoint,
    JawYawCalibration,
    JointCommandCalibration,
    SO101KinematicsProfile,
    load_kinematics_profile,
    solve_plan_kinematics,
)


def _profile() -> SO101KinematicsProfile:
    return SO101KinematicsProfile(
        joint_mappings={
            joint: JointCommandCalibration(1, 0.0, (-180.0, 180.0))
            for joint in FOLLOWER_JOINTS[:-1]
        },
        jaw_yaw=JawYawCalibration(1, 0.0),
        gripper_open=GripperEndpoint(0.25, 100.0),
        gripper_closed_by_shape={
            shape: GripperEndpoint(0.0, 20.0) for shape in Shape
        },
        max_joint_step_deg=5.0,
        max_gripper_step_percent=5.0,
    )


def _payload() -> dict:
    profile = _profile()
    return {
        "schema_version": 1,
        "joint_mappings": {
            joint: {
                "direction": item.direction,
                "offset_deg": item.offset_deg,
                "command_range_deg": list(item.command_range_deg),
            }
            for joint, item in profile.joint_mappings.items()
        },
        "jaw_yaw_to_wrist_roll": {"direction": -1, "offset_rad": 0.1},
        "gripper": {
            "open": {"model_rad": 0.25, "lerobot_percent": 100.0},
            "closed_by_shape": {
                shape.value: {"model_rad": 0.0, "lerobot_percent": 20.0}
                for shape in Shape
            },
        },
        "max_joint_step_deg": 5.0,
        "max_gripper_step_percent": 5.0,
    }


class SO101KinematicsCalibrationTests(unittest.TestCase):
    def test_joint_mapping_applies_measured_direction_offset_and_range(self) -> None:
        mapping = JointCommandCalibration(-1, 12.0, (-30.0, 30.0))
        self.assertAlmostEqual(mapping.map_radians(0.1, joint="wrist_roll"), 6.270422)
        with self.assertRaisesRegex(ValueError, "outside its local calibrated range"):
            mapping.map_radians(1.0, joint="wrist_roll")

    def test_profile_loads_all_joint_yaw_and_shape_gripper_mappings(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "arm-calibration.json"
            path.write_text(json.dumps(_payload()), encoding="utf-8")
            profile = load_kinematics_profile(path)
        self.assertEqual(set(profile.joint_mappings), set(FOLLOWER_JOINTS[:-1]))
        self.assertEqual(set(profile.gripper_closed_by_shape), set(Shape))
        self.assertEqual(profile.jaw_yaw.to_wrist_roll_rad(90.0), 0.1 - 1.5707963267948966)
        self.assertEqual(profile.safety.relative_target_limits()["gripper"], 5.0)

    def test_profile_rejects_incomplete_or_non_finite_local_calibration(self) -> None:
        payload = _payload()
        del payload["joint_mappings"]["wrist_roll"]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad-calibration.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "all five arm joints"):
                load_kinematics_profile(path)

        with self.assertRaisesRegex(ValueError, "finite"):
            JointCommandCalibration(1, float("nan"), (-90.0, 90.0))


@unittest.skipUnless(
    os.environ.get("SEMANTIMILL_MUJOCO_SCENE") and importlib.util.find_spec("mujoco"),
    "set SEMANTIMILL_MUJOCO_SCENE and install the optional MuJoCo dependency",
)
class SO101MuJoCoKinematicsTests(unittest.TestCase):
    def test_synthetic_eight_waypoint_plan_maps_through_external_so101_model(self) -> None:
        points = (
            ("pregrasp", (250.0, 0.0, 68.0), "open"),
            ("descend", (250.0, 0.0, 18.0), "open"),
            ("close", (250.0, 0.0, 18.0), "closed"),
            ("lift", (250.0, 0.0, 58.0), "closed"),
            ("transfer", (320.0, 0.0, 78.0), "closed"),
            ("place", (320.0, 0.0, 17.0), "closed"),
            ("release", (320.0, 0.0, 17.0), "open"),
            ("retreat", (320.0, 0.0, 68.0), "open"),
        )
        plan = {
            "plan": {
                "target_shape": "triangle",
                "waypoints": [
                    {
                        "stage": stage,
                        "contact_center_robot_mm": list(position),
                        "jaw_yaw_robot_deg": 0.0,
                        "gripper": gripper,
                    }
                    for stage, position, gripper in points
                ],
            }
        }
        scene_path = Path(os.environ["SEMANTIMILL_MUJOCO_SCENE"])
        targets = solve_plan_kinematics(plan, scene_path, _profile())
        self.assertEqual(len(targets), 8)
        self.assertEqual(targets[0].stage.value, "pregrasp")
        self.assertEqual(targets[-1].stage.value, "retreat")
        for target in targets:
            with self.subTest(stage=target.stage.value):
                self.assertLessEqual(target.ik_position_residual_mm, 4.0)
                self.assertEqual(set(target.pose), set(FOLLOWER_JOINTS))


if __name__ == "__main__":
    unittest.main()
