"""Opt-in smoke tests for the simulated cup task in MuJoCo."""

from __future__ import annotations

import importlib.util
import math
import os
import unittest
from pathlib import Path

SCENE_PATH = os.environ.get("SEMANTIMILL_MUJOCO_SCENE")


@unittest.skipUnless(
    SCENE_PATH and importlib.util.find_spec("mujoco"),
    "set SEMANTIMILL_MUJOCO_SCENE and install the optional MuJoCo dependency",
)
class SimulatedCupTaskTests(unittest.TestCase):
    def test_scene_builds_settles_and_renders(self) -> None:
        from semantimill.scene_spec import Split, sample_episode, seeds_in_split
        from semantimill.sim_episode import oracle_observation
        from semantimill.sim_scene import OVERHEAD_CAMERA_NAME, SceneRenderer, body_pose_mm, build_scene, settle

        spec = sample_episode(seeds_in_split(Split.DEVELOPMENT, 1)[0])
        scene = build_scene(spec, Path(SCENE_PATH))
        self.assertTrue(settle(scene))
        for item in spec.objects:
            pose = body_pose_mm(scene, scene.object_bodies[item.object_id])
            self.assertLess(math.hypot(pose["x_mm"] - item.x_mm, pose["y_mm"] - item.y_mm), 2.0)
        with SceneRenderer(scene, OVERHEAD_CAMERA_NAME) as renderer:
            image = renderer.rgb()
        self.assertEqual(image.ndim, 3)
        self.assertEqual(image.shape[2], 3)
        self.assertGreater(float(image.std()), 5.0)
        observation = oracle_observation(scene)
        self.assertEqual(len(observation.cups), len(spec.cups))

    def test_gripper_clearance_shrinks_next_to_a_column(self) -> None:
        from semantimill.scene_spec import Split, sample_episode, seeds_in_split
        from semantimill.sim_episode import ArmExecutor, Column
        from semantimill.sim_scene import build_scene

        scene = build_scene(sample_episode(seeds_in_split(Split.DEVELOPMENT, 1)[0]), Path(SCENE_PATH))
        executor = ArmExecutor(scene, arm_jitter=False)
        try:
            joints, residual, _ = executor.solve((250.0, 0.0, 30.0), 0.0, executor.gripper_angle_for_gap(40.0))
            self.assertLess(residual, 1.0)
            far = executor.gripper_clearance_mm(joints, (Column((250.0, 150.0), 35.0, 110.0),))
            near = executor.gripper_clearance_mm(joints, (Column((250.0, 50.0), 35.0, 110.0),))
            self.assertGreater(far, near)
            self.assertGreater(far, 50.0)
            self.assertEqual(executor.gripper_clearance_mm(joints, ()), math.inf)
        finally:
            executor.close()

    def test_oracle_episode_runs_end_to_end(self) -> None:
        from semantimill.sim_episode import run_episode

        record = run_episode(1, Path(SCENE_PATH), mode="oracle")
        self.assertEqual(record["split"], "development")
        self.assertEqual(record["referent_result"], "correct")
        self.assertIn(record["outcome"], ("success", "execution_failure"))
        self.assertIn("score", record)
        stages = [row["stage"] for row in record["trace"]]
        self.assertIn("grasp", stages)
        self.assertIn("release", stages)

    def test_perception_identification_without_running_the_arm(self) -> None:
        from semantimill.sim_episode import run_episode

        record = run_episode(1, Path(SCENE_PATH), mode="perception", execute=False)
        self.assertEqual(record["outcome"], "identified")
        self.assertEqual(record["referent_result"], "correct")
        self.assertNotIn("trace", record)


if __name__ == "__main__":
    unittest.main()
