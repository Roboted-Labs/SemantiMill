"""Gymnasium interface for the optional SO-101 shape-sorting simulation.

Observations contain simulator ground-truth object poses and task labels. This
is a privileged-state training interface, not a camera or language policy.
Actions are bounded Cartesian tool-midpoint deltas plus a gripper command; an
IK controller maps the tool target to the SO-101 position actuators.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .mujoco_baseline import (
    ARM_JOINTS,
    DEFAULT_GRIPPER_HOLD_RAD,
    GRIPPER_JOINT,
    GRIPPER_OPEN_RAD,
    WRIST_ROLL_JOINT,
    WRIST_ROLL_RAD,
    _TipMidpointIK,
    _id,
)
from .mujoco_shapes import (
    BOARD_ORIGIN_WORLD_M,
    BOARD_TOP_Z_M,
    BOARD_X_MM,
    BOARD_Y_MM,
    OBJECT_HALF_HEIGHT_M,
    _compose_model,
    _randomized_positions,
    capture_task_scene,
    score_simulated_scenes,
)
from .shape_evaluate import load_trial
from .shape_sorting import (
    CircleZone,
    RectZone,
    Shape,
    ShapeColor,
    ShapeSortingScene,
    TriangleZone,
)


_ACTUATED_JOINTS = (*ARM_JOINTS, WRIST_ROLL_JOINT, GRIPPER_JOINT)
_OBSERVATION_OBJECTS = 6
_OBJECT_FEATURES = 9
_TASK_FEATURES = 7
_ROBOT_FEATURES = 15
_OBSERVATION_SIZE = (
    _ROBOT_FEATURES + _OBSERVATION_OBJECTS * _OBJECT_FEATURES + _TASK_FEATURES
)
_ACTION_MM = np.asarray([20.0, 20.0, 20.0], dtype=np.float64)
_Z_MIN_M = BOARD_TOP_Z_M - 0.005
_Z_MAX_M = BOARD_TOP_Z_M + 0.220


def _zone_center_mm(zone: Any) -> tuple[float, float]:
    if isinstance(zone, CircleZone):
        return zone.center.x, zone.center.y
    if isinstance(zone, RectZone):
        return (zone.min_x + zone.max_x) / 2.0, (zone.min_y + zone.max_y) / 2.0
    if isinstance(zone, TriangleZone):
        return (
            sum(point.x for point in zone.vertices) / 3.0,
            sum(point.y for point in zone.vertices) / 3.0,
        )
    raise ValueError(f"unsupported target pocket geometry {type(zone).__name__}")


class SO101ShapeSortingEnv(gym.Env[np.ndarray, np.ndarray]):
    """Bounded, state-observation Gymnasium environment for MuJoCo.

    Args:
        scene_path: User-supplied SO-101 Menagerie ``scene.xml`` path.
        trial_paths: One or more portable SemantiMill trial JSON paths. Reset
            samples one trial when this contains more than one path.
        max_episode_steps: Maximum Cartesian action commands per episode.
        physics_steps_per_action: MuJoCo integration steps per action.
        jitter_mm: Maximum independently sampled x/y start jitter per object.
        roboted_wrist_camera: Compose the integrated wrist mount and generic
            module placeholder into the scene.
        render_mode: ``None`` for headless use or ``"human"`` for the viewer.
    """

    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(
        self,
        *,
        scene_path: str | Path,
        trial_paths: Sequence[str | Path],
        max_episode_steps: int = 60,
        physics_steps_per_action: int = 100,
        jitter_mm: float = 1.0,
        roboted_wrist_camera: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.scene_path = Path(scene_path).expanduser().resolve()
        self.trial_paths = tuple(Path(path).expanduser().resolve() for path in trial_paths)
        if not self.trial_paths:
            raise ValueError("at least one trial JSON path is required")
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")
        if isinstance(max_episode_steps, bool) or not 1 <= max_episode_steps <= 1000:
            raise ValueError("max_episode_steps must be between 1 and 1000")
        if isinstance(physics_steps_per_action, bool) or not 1 <= physics_steps_per_action <= 10000:
            raise ValueError("physics_steps_per_action must be between 1 and 10000")
        if not math.isfinite(jitter_mm) or not 0 <= jitter_mm <= 10:
            raise ValueError("jitter_mm must be finite and between 0 and 10")
        if not self.scene_path.is_file():
            raise FileNotFoundError(f"MuJoCo scene not found: {self.scene_path}")

        self._templates = []
        for trial_path in self.trial_paths:
            task, scene, _ = load_trial(trial_path)
            if len(scene.objects) != _OBSERVATION_OBJECTS:
                raise ValueError(
                    f"{trial_path} has {len(scene.objects)} objects; V1 expects exactly six"
                )
            if not any(
                item.shape is task.target_shape and item.color is task.target_color
                for item in scene.objects
            ):
                raise ValueError(f"{trial_path} does not contain its instructed target")
            ordered_scene = ShapeSortingScene(
                objects=tuple(sorted(scene.objects, key=lambda item: item.object_id)),
                pockets=scene.pockets,
            )
            self._templates.append((task, ordered_scene, trial_path))
        first_scene = self._templates[0][1]
        reference_objects = tuple(
            (item.object_id, item.shape, item.color) for item in first_scene.objects
        )
        for _, scene, trial_path in self._templates[1:]:
            object_signature = tuple(
                (item.object_id, item.shape, item.color) for item in scene.objects
            )
            if object_signature != reference_objects or scene.pockets != first_scene.pockets:
                raise ValueError(
                    f"{trial_path} must use the same six objects and pocket geometry as the first trial"
                )

        self.max_episode_steps = int(max_episode_steps)
        self.physics_steps_per_action = int(physics_steps_per_action)
        self.jitter_mm = float(jitter_mm)
        self.roboted_wrist_camera = bool(roboted_wrist_camera)
        self.render_mode = render_mode
        self.action_space = spaces.Box(
            low=np.full(4, -1.0, dtype=np.float32),
            high=np.full(4, 1.0, dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=np.full(_OBSERVATION_SIZE, -1.0, dtype=np.float32),
            high=np.full(_OBSERVATION_SIZE, 1.0, dtype=np.float32),
            dtype=np.float32,
        )

        self._mujoco: Any | None = None
        self._model: Any | None = None
        self._data: Any | None = None
        self._body_names: dict[str, str] = {}
        self._body_ids: dict[str, int] = {}
        self._actuator_ids: dict[str, int] = {}
        self._joint_ids: dict[str, int] = {}
        self._qpos_addresses: dict[str, int] = {}
        self._dof_addresses: dict[str, int] = {}
        self._controller: _TipMidpointIK | None = None
        self._task: Any | None = None
        self._template_scene: ShapeSortingScene | None = None
        self._initial_scene: ShapeSortingScene | None = None
        self._target_object_id: str | None = None
        self._target_pocket_center: np.ndarray | None = None
        self._target_hold_rad = DEFAULT_GRIPPER_HOLD_RAD
        self._episode_steps = 0
        self._previous_tcp_distance = 0.0
        self._previous_place_distance = 0.0
        self._was_lifted = False
        self._viewer: Any | None = None
        self._freejoint_addresses: dict[str, int] = {}

    def _ensure_compiled_model(self) -> None:
        if self._model is not None:
            return
        if not self._templates:
            raise RuntimeError("no trial templates are configured")
        self._mujoco, self._model, self._body_names = _compose_model(
            self.scene_path,
            self._templates[0][1],
            seed=0,
            jitter_limit_mm=0.0,
            roboted_wrist_camera=self.roboted_wrist_camera,
        )
        self._data = self._mujoco.MjData(self._model)
        self._body_ids = {
            item.object_id: _id(
                self._mujoco,
                self._model,
                self._mujoco.mjtObj.mjOBJ_BODY,
                self._body_names[item.object_id],
            )
            for item in self._templates[0][1].objects
        }
        self._freejoint_addresses = {
            item.object_id: int(
                self._model.jnt_qposadr[
                    _id(
                        self._mujoco,
                        self._model,
                        self._mujoco.mjtObj.mjOBJ_JOINT,
                        f"{self._body_names[item.object_id]}_freejoint",
                    )
                ]
            )
            for item in self._templates[0][1].objects
        }
        self._actuator_ids = {
            name: _id(
                self._mujoco,
                self._model,
                self._mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            for name in _ACTUATED_JOINTS
        }
        self._joint_ids = {
            name: _id(
                self._mujoco,
                self._model,
                self._mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            for name in _ACTUATED_JOINTS
        }
        self._qpos_addresses = {
            name: int(self._model.jnt_qposadr[self._joint_ids[name]])
            for name in _ACTUATED_JOINTS
        }
        self._dof_addresses = {
            name: int(self._model.jnt_dofadr[self._joint_ids[name]])
            for name in _ACTUATED_JOINTS
        }
        self._controller = _TipMidpointIK(self._mujoco, self._model, self._data)

    def _require_model(self) -> tuple[Any, Any, Any, _TipMidpointIK]:
        if (
            self._mujoco is None
            or self._model is None
            or self._data is None
            or self._controller is None
        ):
            raise RuntimeError("call reset() before using the simulation")
        return self._mujoco, self._model, self._data, self._controller

    def _target_body_id(self) -> int:
        if self._target_object_id is None:
            raise RuntimeError("call reset() before using the simulation")
        return self._body_ids[self._target_object_id]

    def _scene_snapshot(self) -> ShapeSortingScene:
        mujoco, model, data, _ = self._require_model()
        if self._template_scene is None:
            raise RuntimeError("call reset() before using the simulation")
        return capture_task_scene(mujoco, model, data, self._template_scene, self._body_names)

    def _object_positions_world(self) -> dict[str, np.ndarray]:
        _, _, data, _ = self._require_model()
        return {
            object_id: data.xpos[body_id].copy()
            for object_id, body_id in self._body_ids.items()
        }

    def _lifted(self) -> bool:
        _, _, data, _ = self._require_model()
        return float(data.xpos[self._target_body_id()][2]) > (
            BOARD_TOP_Z_M + OBJECT_HALF_HEIGHT_M + 0.010
        )

    def _place_distance(self) -> float:
        _, _, data, _ = self._require_model()
        if self._target_pocket_center is None:
            raise RuntimeError("call reset() before using the simulation")
        target = data.xpos[self._target_body_id()]
        goal = self._target_pocket_center
        return float(np.linalg.norm(target[:2] - goal))

    def _target_tcp_distance(self) -> float:
        _, _, data, controller = self._require_model()
        target = data.xpos[self._target_body_id()]
        return float(np.linalg.norm(controller.midpoint() - target))

    def _set_actuator_targets(self, target_qpos: np.ndarray, gripper_rad: float) -> None:
        mujoco, model, data, _ = self._require_model()
        for name, value in zip(ARM_JOINTS, target_qpos):
            data.ctrl[self._actuator_ids[name]] = float(value)
        data.ctrl[self._actuator_ids[WRIST_ROLL_JOINT]] = WRIST_ROLL_RAD
        data.ctrl[self._actuator_ids[GRIPPER_JOINT]] = float(gripper_rad)
        for _ in range(self.physics_steps_per_action):
            mujoco.mj_step(model, data)

    def _observation(self) -> np.ndarray:
        mujoco, model, data, controller = self._require_model()
        if self._task is None or self._template_scene is None:
            raise RuntimeError("call reset() before using the simulation")
        features: list[float] = []
        for name in _ACTUATED_JOINTS:
            joint_id = self._joint_ids[name]
            qpos = float(data.qpos[self._qpos_addresses[name]])
            lower, upper = model.jnt_range[joint_id]
            center = (float(lower) + float(upper)) / 2.0
            half_range = max((float(upper) - float(lower)) / 2.0, 1.0e-6)
            features.append(float(np.clip((qpos - center) / half_range, -1.0, 1.0)))
        for name in _ACTUATED_JOINTS:
            qvel = float(data.qvel[self._dof_addresses[name]])
            features.append(float(np.clip(qvel / 5.0, -1.0, 1.0)))

        tcp = controller.midpoint()
        features.extend(
            [
                float(np.clip((tcp[0] - BOARD_ORIGIN_WORLD_M[0]) / (BOARD_X_MM / 2000), -1, 1)),
                float(np.clip((tcp[1] - BOARD_ORIGIN_WORLD_M[1]) / (BOARD_Y_MM / 2000), -1, 1)),
                float(np.clip((tcp[2] - BOARD_TOP_Z_M) / 0.220, -1, 1)),
            ]
        )

        target_object_id = self._target_object_id
        for item in self._template_scene.objects:
            position = data.xpos[self._body_ids[item.object_id]]
            features.extend(
                [
                    float(np.clip((position[0] - BOARD_ORIGIN_WORLD_M[0]) / (BOARD_X_MM / 2000), -1, 1)),
                    float(np.clip((position[1] - BOARD_ORIGIN_WORLD_M[1]) / (BOARD_Y_MM / 2000), -1, 1)),
                    float(np.clip((position[2] - BOARD_TOP_Z_M) / 0.100, -1, 1)),
                    float(item.shape is Shape.CIRCLE),
                    float(item.shape is Shape.SQUARE),
                    float(item.shape is Shape.TRIANGLE),
                    float(item.color is ShapeColor.TEAL),
                    float(item.color is ShapeColor.ORANGE),
                    float(item.object_id == target_object_id),
                ]
            )

        pocket_x, pocket_y = _zone_center_mm(
            next(
                pocket.zone
                for pocket in self._template_scene.pockets
                if pocket.shape is self._task.target_shape
            )
        )
        features.extend(
            [
                float(np.clip(pocket_x / (BOARD_X_MM / 2.0), -1, 1)),
                float(np.clip(pocket_y / (BOARD_Y_MM / 2.0), -1, 1)),
                float(self._task.target_shape is Shape.CIRCLE),
                float(self._task.target_shape is Shape.SQUARE),
                float(self._task.target_shape is Shape.TRIANGLE),
                float(self._task.target_color is ShapeColor.TEAL),
                float(self._task.target_color is ShapeColor.ORANGE),
            ]
        )
        observation = np.asarray(features, dtype=np.float32)
        if observation.shape != (self.observation_space.shape[0],):
            raise RuntimeError(
                f"internal observation size mismatch: expected {self.observation_space.shape[0]}, "
                f"got {observation.shape[0]}"
            )
        return np.clip(observation, -1.0, 1.0).astype(np.float32, copy=False)

    def _info(self, *, fault: str | None = None) -> dict[str, Any]:
        if self._task is None or self._initial_scene is None:
            return {}
        current = self._scene_snapshot()
        evaluation = score_simulated_scenes(self._task, self._initial_scene, current)
        positions = self._object_positions_world()
        info: dict[str, Any] = {
            "task_id": self._task.task_id,
            "trial_path": str(self.trial_paths[self._active_trial_index]),
            "step": self._episode_steps,
            "lifted": self._lifted(),
            "target_center_task_mm": {
                "x": next(item.position.x for item in current.objects if item.object_id == self._target_object_id),
                "y": next(item.position.y for item in current.objects if item.object_id == self._target_object_id),
            },
            "evaluation": {
                "status": evaluation.status.value,
                "reasons": [reason.value for reason in evaluation.reasons],
                "target_in_pocket": evaluation.target_in_pocket,
                "non_target_displacements_mm": {
                    item.object_id: item.distance_mm
                    for item in evaluation.non_target_displacements
                },
            },
            "simulated_seconds": float(self._data.time),
            "object_z_m": {key: float(value[2]) for key, value in positions.items()},
        }
        if fault is not None:
            info["fault"] = fault
        return info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._close_viewer()
        requested_index = None if options is None else options.get("trial_index")
        if requested_index is None:
            self._active_trial_index = int(self.np_random.integers(len(self._templates)))
        else:
            if isinstance(requested_index, bool) or not 0 <= requested_index < len(self._templates):
                raise ValueError("options['trial_index'] must identify a configured trial")
            self._active_trial_index = int(requested_index)
        self._task, self._template_scene, trial_path = self._templates[self._active_trial_index]
        seed_for_scene = int(self.np_random.integers(0, 2**31 - 1))
        self._ensure_compiled_model()
        self._mujoco.mj_resetData(self._model, self._data)
        randomized = _randomized_positions(
            self._template_scene,
            seed=seed_for_scene,
            jitter_limit_mm=self.jitter_mm,
        )
        for item in self._template_scene.objects:
            qpos_address = self._freejoint_addresses[item.object_id]
            x_mm, y_mm = randomized[item.object_id]
            self._data.qpos[qpos_address : qpos_address + 3] = (
                BOARD_ORIGIN_WORLD_M[0] + x_mm / 1000.0,
                BOARD_ORIGIN_WORLD_M[1] + y_mm / 1000.0,
                BOARD_TOP_Z_M + OBJECT_HALF_HEIGHT_M + 0.0002,
            )
            self._data.qpos[qpos_address + 3 : qpos_address + 7] = (1.0, 0.0, 0.0, 0.0)
        candidates = tuple(
            item
            for item in self._template_scene.objects
            if item.shape is self._task.target_shape and item.color is self._task.target_color
        )
        if len(candidates) != 1:
            raise ValueError(f"{trial_path} must contain exactly one instructed target")
        self._target_object_id = candidates[0].object_id
        target_pocket = next(
            pocket.zone
            for pocket in self._template_scene.pockets
            if pocket.shape is self._task.target_shape
        )
        pocket_x_mm, pocket_y_mm = _zone_center_mm(target_pocket)
        self._target_pocket_center = np.asarray(
            [
                BOARD_ORIGIN_WORLD_M[0] + pocket_x_mm / 1000.0,
                BOARD_ORIGIN_WORLD_M[1] + pocket_y_mm / 1000.0,
            ],
            dtype=np.float64,
        )
        self._target_hold_rad = (
            0.05 if self._task.target_shape is Shape.CIRCLE else DEFAULT_GRIPPER_HOLD_RAD
        )
        for name in (*ARM_JOINTS, WRIST_ROLL_JOINT):
            self._data.ctrl[self._actuator_ids[name]] = float(
                self._data.qpos[self._qpos_addresses[name]]
            )
        self._data.ctrl[self._actuator_ids[WRIST_ROLL_JOINT]] = WRIST_ROLL_RAD
        self._data.ctrl[self._actuator_ids[GRIPPER_JOINT]] = GRIPPER_OPEN_RAD
        for _ in range(min(100, self.physics_steps_per_action)):
            self._mujoco.mj_step(self._model, self._data)
        self._mujoco.mj_forward(self._model, self._data)
        self._initial_scene = self._scene_snapshot()
        self._episode_steps = 0
        self._previous_tcp_distance = self._target_tcp_distance()
        self._previous_place_distance = self._place_distance()
        self._was_lifted = self._lifted()
        if self.render_mode == "human":
            self._ensure_viewer()
        return self._observation(), {
            "task_id": self._task.task_id,
            "trial_path": str(trial_path),
            "seed": seed,
            "scene_seed": seed_for_scene,
            "observation_mode": "privileged simulator state",
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        mujoco, model, data, controller = self._require_model()
        if self._initial_scene is None or self._task is None:
            raise RuntimeError("call reset() before step()")
        action_array = np.asarray(action, dtype=np.float64)
        if action_array.shape != (4,) or not np.all(np.isfinite(action_array)):
            raise ValueError("action must be a finite four-element vector")
        action_array = np.clip(action_array, -1.0, 1.0)
        current_tcp = controller.midpoint().copy()
        target_tcp = current_tcp.copy()
        target_tcp[:3] += action_array[:3] * (_ACTION_MM / 1000.0)
        target_tcp[0] = np.clip(
            target_tcp[0], BOARD_ORIGIN_WORLD_M[0] - 0.125, BOARD_ORIGIN_WORLD_M[0] + 0.125
        )
        target_tcp[1] = np.clip(
            target_tcp[1], BOARD_ORIGIN_WORLD_M[1] - 0.075, BOARD_ORIGIN_WORLD_M[1] + 0.075
        )
        target_tcp[2] = np.clip(target_tcp[2], _Z_MIN_M, _Z_MAX_M)
        close_fraction = (float(action_array[3]) + 1.0) / 2.0
        gripper_target = GRIPPER_OPEN_RAD + close_fraction * (
            self._target_hold_rad - GRIPPER_OPEN_RAD
        )
        try:
            target_qpos, ik_error, tilt_error, _ = controller.solve(
                target_tcp,
                gripper_rad=gripper_target,
                wrist_roll_rad=WRIST_ROLL_RAD,
            )
            if ik_error > 0.004:
                raise RuntimeError(
                    f"IK residual {ik_error * 1000:.2f} mm; tool-axis residual "
                    f"{tilt_error:.3f} is recorded but not a reachability gate"
                )
        except RuntimeError as exc:
            self._episode_steps += 1
            info = self._info(fault=f"ik_unreachable: {exc}")
            return self._observation(), -1.0, True, False, info

        self._set_actuator_targets(target_qpos, gripper_target)
        self._episode_steps += 1
        target_distance = self._target_tcp_distance()
        place_distance = self._place_distance()
        lifted = self._lifted()
        reward = -0.01
        if lifted:
            reward += 4.0 * (self._previous_place_distance - place_distance)
            if not self._was_lifted:
                reward += 0.5
        else:
            reward += 4.0 * (self._previous_tcp_distance - target_distance)
        reward -= 0.20 * max(0.0, self._previous_place_distance - place_distance) if not lifted else 0.0
        self._previous_tcp_distance = target_distance
        self._previous_place_distance = place_distance
        self._was_lifted = lifted

        current_scene = self._scene_snapshot()
        evaluation = score_simulated_scenes(self._task, self._initial_scene, current_scene)
        success = evaluation.status.value == "success"
        if success:
            reward += 5.0
        distractor_penalty_mm = sum(
            displacement.distance_mm
            for displacement in evaluation.non_target_displacements
        )
        reward -= min(2.0, distractor_penalty_mm * 0.002)
        positions = self._object_positions_world()
        fell_off = any(
            value[2] < BOARD_TOP_Z_M - 0.080
            or abs(value[0] - BOARD_ORIGIN_WORLD_M[0]) > BOARD_X_MM / 2000 + 0.060
            or abs(value[1] - BOARD_ORIGIN_WORLD_M[1]) > BOARD_Y_MM / 2000 + 0.060
            for value in positions.values()
        )
        if fell_off:
            reward -= 5.0
        terminated = bool(success or fell_off)
        truncated = bool(not terminated and self._episode_steps >= self.max_episode_steps)
        info = self._info(fault="object_left_board" if fell_off else None)
        info.update(
            {
                "ik_residual_mm": ik_error * 1000.0,
                "tool_axis_residual": tilt_error,
                "shaping_reward": float(reward),
                "success": success,
            }
        )
        if self.render_mode == "human":
            self._viewer.sync()
        return self._observation(), float(reward), terminated, truncated, info

    def _ensure_viewer(self) -> None:
        if self._viewer is None:
            from mujoco import viewer

            _, model, data, _ = self._require_model()
            self._viewer = viewer.launch_passive(model, data)

    def render(self) -> None:
        if self.render_mode == "human":
            self._ensure_viewer()
            self._viewer.sync()
        return None

    def _close_viewer(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def close(self) -> None:
        self._close_viewer()


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run random-action episodes through the SemantiMill Gymnasium simulation."
    )
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 Menagerie scene.xml")
    parser.add_argument(
        "--trial",
        type=Path,
        action="append",
        default=None,
        help="trial JSON (repeat to sample multiple fixtures; defaults to the triangle fixture)",
    )
    parser.add_argument("--episodes", type=int, default=1, help="number of seeded episodes")
    parser.add_argument("--seed", type=int, default=0, help="base random seed")
    parser.add_argument("--max-steps", type=int, default=60, help="Cartesian commands per episode")
    parser.add_argument("--jitter-mm", type=float, default=1.0, help="maximum start jitter per axis")
    parser.add_argument("--viewer", action="store_true", help="show each episode in the MuJoCo viewer")
    args = parser.parse_args(argv)
    if not 1 <= args.episodes <= 10000:
        parser.error("--episodes must be between 1 and 10000")
    trial_paths = args.trial or [root / "examples" / "shape_sorting_trial.json"]
    try:
        env = SO101ShapeSortingEnv(
            scene_path=args.scene,
            trial_paths=trial_paths,
            max_episode_steps=args.max_steps,
            jitter_mm=args.jitter_mm,
            render_mode="human" if args.viewer else None,
        )
        records = []
        for index in range(args.episodes):
            observation, reset_info = env.reset(seed=args.seed + index)
            total_reward = 0.0
            terminated = truncated = False
            info: dict[str, Any] = {}
            while not (terminated or truncated):
                action = env.action_space.sample()
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
            records.append(
                {
                    "seed": args.seed + index,
                    "task_id": reset_info["task_id"],
                    "steps": info.get("step"),
                    "total_reward": total_reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    "success": info.get("success", False),
                    "evaluation": info.get("evaluation"),
                    "fault": info.get("fault"),
                }
            )
        env.close()
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    successes = sum(bool(item["success"]) for item in records)
    print(
        json.dumps(
            {
                "evidence": "random-action Gymnasium simulation; privileged state; no physical robot",
                "episodes": len(records),
                "successes": successes,
                "success_rate": successes / len(records),
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
