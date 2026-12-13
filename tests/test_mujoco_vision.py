"""Opt-in integration tests for rendered-pixel-driven MuJoCo pick-and-place."""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = os.environ.get("SEMANTIMILL_MUJOCO_SCENE")
OPTIONAL_DEPS = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(
    SCENE_PATH and OPTIONAL_DEPS,
    "set SEMANTIMILL_MUJOCO_SCENE and install MuJoCo plus requirements-vision.txt",
)
class RenderedVisionGuidedMuJoCoTests(unittest.TestCase):
    def test_all_six_shape_color_targets_drive_simulated_pick_and_place(self) -> None:
        from semantimill.mujoco_vision import run_vision_guided_trial

        trial_names = (
            "shape_sorting_trial.json",
            "shape_sorting_circle_trial.json",
            "shape_sorting_square_trial.json",
            "shape_sorting_orange_triangle_trial.json",
            "shape_sorting_orange_circle_trial.json",
            "shape_sorting_orange_square_trial.json",
        )
        results = [
            run_vision_guided_trial(
                Path(SCENE_PATH),
                REPO_ROOT / "examples" / name,
                seed=0,
                jitter_mm=1.0,
                width=640,
                height=480,
            )
            for name in trial_names
        ]
        for result in results:
            with self.subTest(task=result["task_id"]):
                self.assertTrue(result["perception"]["inventory_complete"])
                self.assertEqual(result["perception"]["detected_objects"], 6)
                self.assertLessEqual(result["perception"]["position_error_mm"], 5.0)
                self.assertEqual(result["control_target_source"], "camera_detection")
                self.assertEqual(
                    result["control_target_height_source"], "configured_shape_geometry"
                )
                self.assertEqual(
                    result["controller_inputs"]["target_xy"], "rendered_camera_detection"
                )
                self.assertEqual(
                    result["controller_inputs"]["requested_identity"],
                    "instruction_shape_color_matched_to_unique_detection",
                )
                self.assertEqual(result["score"]["status"], "success")
