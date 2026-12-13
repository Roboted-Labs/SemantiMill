"""Opt-in test for the saved eight-waypoint V2 plan in MuJoCo."""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = os.environ.get("SEMANTIMILL_MUJOCO_SCENE")


@unittest.skipUnless(
    SCENE_PATH and importlib.util.find_spec("mujoco"),
    "set SEMANTIMILL_MUJOCO_SCENE and install the optional MuJoCo dependency",
)
class SavedPlanMuJoCoTests(unittest.TestCase):
    def test_saved_eight_stage_plan_is_upright_and_collision_free_across_jitter(self) -> None:
        from semantimill.mujoco_plan import run_plan_trial

        source = (209.97904191616766, 0.0074850299401134635)
        destination = (325.0, 30.0)
        points = (
            ("pregrasp", (*source, 88.0), 28.0, "open"),
            ("descend", (*source, 18.0), 28.0, "open"),
            ("close", (*source, 18.0), 28.0, "closed"),
            ("lift", (*source, 138.0), 28.0, "closed"),
            ("transfer", (*destination, 138.0), -90.0, "closed"),
            ("place", (*destination, 18.0), -90.0, "closed"),
            ("release", (*destination, 18.0), -90.0, "open"),
            ("retreat", (*destination, 88.0), -90.0, "open"),
        )
        saved_plan = {
            "plan": {
                "task_id": "synthetic-v2-test",
                "target_object_id": "teal-triangle",
                "target_shape": "triangle",
                "target_color": "teal",
                "waypoints": [
                    {
                        "stage": stage,
                        "contact_center_robot_mm": list(position),
                        "jaw_yaw_robot_deg": yaw,
                        "gripper": gripper,
                    }
                    for stage, position, yaw, gripper in points
                ],
            }
        }
        for seed in range(10):
            with self.subTest(seed=seed):
                report, _, _ = run_plan_trial(
                    Path(SCENE_PATH),
                    REPOSITORY_ROOT / "examples" / "shape_sorting_trial.json",
                    saved_plan,
                    seed=seed,
                    jitter_mm=1.0,
                    roboted_wrist_camera=True,
                )

                self.assertEqual(report["plan_waypoints"], 8)
                self.assertEqual(report["score"]["status"], "success")
                self.assertEqual(report["score"]["geometric_status"], "success")
                self.assertTrue(report["score"]["target_in_pocket"])
                self.assertTrue(report["score"]["target_upright"])
                self.assertLessEqual(
                    report["score"]["target_upright_error_deg"],
                    report["score"]["upright_tolerance_deg"],
                )
                self.assertEqual(report["score"]["non_target_displacements_mm"], [])
                contacts = report["contact_diagnostics"]
                self.assertTrue(contacts["collision_free_in_synthetic_model"])
                self.assertEqual(
                    contacts["observations_by_kind"]["non_target_object_robot_contact"],
                    0,
                )
                self.assertEqual(contacts["observations_by_kind"]["robot_board_contact"], 0)
                self.assertEqual(contacts["observations_by_kind"]["robot_self_contact"], 0)
                self.assertGreater(
                    contacts["observations_by_kind"]["target_object_robot_contact"],
                    0,
                )
                self.assertEqual(
                    [item["stage"] for item in report["stage_trace"]],
                    [stage for stage, _, _, _ in points],
                )


if __name__ == "__main__":
    unittest.main()
