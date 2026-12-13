"""No-device tests for the guarded SO-101/LeRobot interface and joint bounds."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from semantimill.so101 import (
    FOLLOWER_JOINTS,
    SO101ConnectionSpec,
    connect_follower_for_reading,
    inspect_follower_setup,
)
from semantimill.so101_motion import JointSafetyProfile, lerobot_action, plan_joint_path


def _spec() -> SO101ConnectionSpec:
    return SO101ConnectionSpec(
        port="COM17",
        follower_id="test_follower",
        max_relative_target={joint: 2.0 for joint in FOLLOWER_JOINTS},
    )


def _safety_profile() -> JointSafetyProfile:
    return JointSafetyProfile(
        body_ranges_deg={joint: (-90.0, 90.0) for joint in FOLLOWER_JOINTS[:-1]},
        gripper_range_percent=(0.0, 100.0),
        max_joint_step_deg=5.0,
        max_gripper_step_percent=10.0,
    )


class _FakeRobot:
    def __init__(self):
        self.is_connected = False
        self.connect_args = None
        self.disconnect_calls = 0

    def connect(self, *, calibrate=True):
        self.connect_args = {"calibrate": calibrate}
        self.is_connected = True

    def get_observation(self):
        return {f"{joint}.pos": 0.0 for joint in FOLLOWER_JOINTS}

    def disconnect(self):
        self.disconnect_calls += 1
        self.is_connected = False


class SO101PreflightTests(unittest.TestCase):
    def test_preflight_checks_host_port_version_and_calibration_without_io(self) -> None:
        with TemporaryDirectory() as temporary:
            calibration = Path(temporary) / "test_follower.json"
            calibration.write_text("{}", encoding="utf-8")
            report = inspect_follower_setup(
                _spec(),
                visible_ports=("COM17",),
                installed_lerobot_version="0.7.0",
                calibration_path=calibration,
            )

        self.assertTrue(report.ready_for_explicit_connection)
        self.assertTrue(report.port_visible)
        self.assertTrue(report.calibration_present)
        self.assertFalse(report.serial_io)
        self.assertFalse(report.motor_io)
        self.assertTrue(any("configure" in note for note in report.notes))
        self.assertTrue(any("torque" in note for note in report.notes))

    def test_preflight_rejects_missing_port_version_or_local_calibration(self) -> None:
        with TemporaryDirectory() as temporary:
            report = inspect_follower_setup(
                _spec(),
                visible_ports=(),
                installed_lerobot_version="0.6.1",
                calibration_path=Path(temporary) / "missing.json",
            )
        self.assertFalse(report.ready_for_explicit_connection)
        self.assertFalse(report.port_visible)
        self.assertFalse(report.calibration_present)

    def test_connect_requires_explicit_register_and_disconnect_acknowledgements(self) -> None:
        robot = _FakeRobot()
        calls = []

        def factory(spec):
            calls.append(spec)
            return robot

        with self.assertRaises(PermissionError):
            connect_follower_for_reading(
                _spec(),
                acknowledge_leRobot_configuration_writes=False,
                acknowledge_torque_disable_on_disconnect=True,
                robot_factory=factory,
            )
        self.assertEqual(calls, [])
        self.assertFalse(robot.is_connected)

    def test_read_session_connects_without_calibration_or_motion_and_disconnects_explicitly(self) -> None:
        robot = _FakeRobot()
        with TemporaryDirectory() as temporary:
            calibration = Path(temporary) / "test_follower.json"
            calibration.write_text("{}", encoding="utf-8")
            session = connect_follower_for_reading(
                _spec(),
                acknowledge_leRobot_configuration_writes=True,
                acknowledge_torque_disable_on_disconnect=True,
                visible_ports=("COM17",),
                installed_lerobot_version="0.7.0",
                calibration_path=calibration,
                robot_factory=lambda spec: robot,
            )
        self.assertEqual(robot.connect_args, {"calibrate": False})
        self.assertEqual(session.initial_positions, {joint: 0.0 for joint in FOLLOWER_JOINTS})
        self.assertFalse(hasattr(session, "send_action"))
        self.assertEqual(session.read_positions()["shoulder_pan"], 0.0)
        session.close()
        self.assertEqual(robot.disconnect_calls, 1)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            session.read_positions()


class JointTrajectoryBoundsTests(unittest.TestCase):
    def test_path_interpolates_each_full_pose_within_step_caps(self) -> None:
        current = {joint: 0.0 for joint in FOLLOWER_JOINTS}
        target = {joint: 0.0 for joint in FOLLOWER_JOINTS}
        target["shoulder_pan"] = 12.0
        target["elbow_flex"] = -7.0
        target["gripper"] = 25.0
        path = plan_joint_path(current, (target,), _safety_profile())

        self.assertEqual(len(path), 3)
        self.assertEqual(path[-1], target)
        previous = current
        for pose in path:
            self.assertEqual(set(pose), set(FOLLOWER_JOINTS))
            for joint in FOLLOWER_JOINTS[:-1]:
                self.assertLessEqual(abs(pose[joint] - previous[joint]), 5.0)
            self.assertLessEqual(abs(pose["gripper"] - previous["gripper"]), 10.0)
            previous = pose

    def test_joint_path_rejects_unmeasured_out_of_range_and_incomplete_targets(self) -> None:
        current = {joint: 0.0 for joint in FOLLOWER_JOINTS}
        target = dict(current)
        target["wrist_roll"] = 91.0
        with self.assertRaisesRegex(ValueError, "outside the measured range"):
            plan_joint_path(current, (target,), _safety_profile())
        with self.assertRaisesRegex(ValueError, "all six"):
            plan_joint_path(current, ({"shoulder_pan": 0.0},), _safety_profile())

    def test_lerobot_action_uses_joint_position_keys_and_rejects_non_finite_values(self) -> None:
        pose = {joint: 0.0 for joint in FOLLOWER_JOINTS}
        action = lerobot_action(pose)
        self.assertEqual(set(action), {f"{joint}.pos" for joint in FOLLOWER_JOINTS})
        pose["gripper"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            lerobot_action(pose)


if __name__ == "__main__":
    unittest.main()
