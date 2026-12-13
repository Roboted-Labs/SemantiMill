"""Deterministic, contact-based pick-and-place baseline for MuJoCo.

This is a simulation-only controller used to exercise the scene/action/state
contract. It is neither a learned policy nor a physical-control interface.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

from .mujoco_shapes import (
    BOARD_ORIGIN_WORLD_M,
    BOARD_TOP_Z_M,
    OBJECT_HALF_HEIGHT_M,
    _compose_model,
    _task_to_world_xy,
    capture_task_scene,
    score_simulated_scenes,
)
from .shape_evaluate import load_trial
from .shape_sorting import CircleZone, RectZone, Shape, ShapeSortingScene, TriangleZone


ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
WRIST_ROLL_JOINT = "wrist_roll"
GRIPPER_JOINT = "gripper"
WRIST_ROLL_RAD = 0.0
GRIPPER_OPEN_RAD = 0.25
CIRCLE_GRIPPER_HOLD_RAD = 0.05
DEFAULT_GRIPPER_HOLD_RAD = 0.0
PREGRASP_HEIGHT_M = 0.060
TRANSPORT_CLEARANCE_M = 0.110
POSITION_IK_TOLERANCE_M = 0.0008
TOOL_TILT_TOLERANCE_RAD = 0.02
TOOL_AXIS_X_TARGET = -0.15
MAX_IK_ITERATIONS = 300
MAX_JOINT_STEP_RAD = 0.08


def _id(mujoco: Any, model: Any, object_type: Any, name: str) -> int:
    result = int(mujoco.mj_name2id(model, object_type, name))
    if result < 0:
        raise ValueError(f"SO-101 scene is missing required named element {name!r}")
    return result


def _target_pocket_center(scene: ShapeSortingScene, shape: Any) -> tuple[float, float]:
    for pocket in scene.pockets:
        if pocket.shape is not shape:
            continue
        zone = pocket.zone
        if isinstance(zone, CircleZone):
            return zone.center.x, zone.center.y
        if isinstance(zone, RectZone):
            return (zone.min_x + zone.max_x) / 2.0, (zone.min_y + zone.max_y) / 2.0
        if isinstance(zone, TriangleZone):
            return (
                sum(vertex.x for vertex in zone.vertices) / 3.0,
                sum(vertex.y for vertex in zone.vertices) / 3.0,
            )
    raise ValueError(f"no pocket exists for target shape {shape.value!r}")


class _TipMidpointIK:
    """Position IK with a null-space preference for a stable tool approach."""

    def __init__(self, mujoco: Any, model: Any, data: Any) -> None:
        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.joint_ids = [
            _id(mujoco, model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ARM_JOINTS
        ]
        self.qpos_addresses = [int(model.jnt_qposadr[index]) for index in self.joint_ids]
        self.dof_addresses = [int(model.jnt_dofadr[index]) for index in self.joint_ids]
        self.joint_ranges = [model.jnt_range[index].copy() for index in self.joint_ids]
        self.tip_geom_ids = [
            _id(mujoco, model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")
        ]
        self.tip_body_ids = [int(model.geom_bodyid[index]) for index in self.tip_geom_ids]
        self.gripper_body_id = _id(
            mujoco, model, mujoco.mjtObj.mjOBJ_BODY, "gripper"
        )
        self.roll_joint_id = _id(
            mujoco, model, mujoco.mjtObj.mjOBJ_JOINT, WRIST_ROLL_JOINT
        )
        self.roll_qpos_address = int(model.jnt_qposadr[self.roll_joint_id])
        self.gripper_joint_id = _id(
            mujoco, model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT
        )
        self.gripper_qpos_address = int(model.jnt_qposadr[self.gripper_joint_id])

    def midpoint(self) -> Any:
        return (
            self.data.geom_xpos[self.tip_geom_ids[0]]
            + self.data.geom_xpos[self.tip_geom_ids[1]]
        ) / 2.0

    def _midpoint_jacobian(self) -> Any:
        import numpy as np

        jacobians = []
        for geom_id, body_id in zip(self.tip_geom_ids, self.tip_body_ids):
            position_jacobian = np.zeros((3, self.model.nv), dtype=float)
            self.mujoco.mj_jac(
                self.model,
                self.data,
                position_jacobian,
                None,
                self.data.geom_xpos[geom_id].copy(),
                body_id,
            )
            jacobians.append(position_jacobian)
        return (jacobians[0] + jacobians[1]) / 2.0

    def _tool_axis_and_jacobian(self) -> tuple[Any, Any]:
        import numpy as np

        rotation = self.data.xmat[self.gripper_body_id].reshape(3, 3)
        tool_z = rotation[:, 2].copy()
        angular_jacobian = np.zeros((3, self.model.nv), dtype=float)
        self.mujoco.mj_jacBody(
            self.model,
            self.data,
            None,
            angular_jacobian,
            self.gripper_body_id,
        )
        axis_jacobian = np.cross(angular_jacobian.T, tool_z).T
        return tool_z, axis_jacobian

    def solve(
        self,
        target_m: Any,
        *,
        gripper_rad: float,
        wrist_roll_rad: float,
    ) -> tuple[Any, float, float, int]:
        import numpy as np

        original_qpos = self.data.qpos.copy()
        self.data.qpos[self.gripper_qpos_address] = gripper_rad
        self.data.qpos[self.roll_qpos_address] = wrist_roll_rad
        self.mujoco.mj_forward(self.model, self.data)
        iteration = 0
        for iteration in range(MAX_IK_ITERATIONS):
            error = target_m - self.midpoint()
            tool_z, axis_jacobian = self._tool_axis_and_jacobian()
            tilt_error = TOOL_AXIS_X_TARGET - float(tool_z[0])
            if (
                float(np.linalg.norm(error)) <= POSITION_IK_TOLERANCE_M
                and abs(tilt_error) <= TOOL_TILT_TOLERANCE_RAD
            ):
                break
            position_jacobian = self._midpoint_jacobian()[:, self.dof_addresses]
            orientation_row = axis_jacobian[0, self.dof_addresses]
            damping = 1.0e-5
            try:
                position_pseudoinverse = position_jacobian.T @ np.linalg.solve(
                    position_jacobian @ position_jacobian.T + damping * np.eye(3),
                    np.eye(3),
                )
            except np.linalg.LinAlgError as exc:
                self.data.qpos[:] = original_qpos
                self.mujoco.mj_forward(self.model, self.data)
                raise RuntimeError("IK Jacobian became singular") from exc
            nullspace = np.eye(len(self.dof_addresses)) - position_pseudoinverse @ position_jacobian
            orientation_direction = nullspace @ orientation_row
            orientation_denominator = float(orientation_row @ orientation_direction) + damping
            if float(np.linalg.norm(error)) > POSITION_IK_TOLERANCE_M:
                delta = position_pseudoinverse @ error
            else:
                delta = orientation_direction * tilt_error / orientation_denominator
                largest_orientation_step = float(np.max(np.abs(delta)))
                if largest_orientation_step > 0.02:
                    delta *= 0.02 / largest_orientation_step
            largest = float(np.max(np.abs(delta)))
            if largest > MAX_JOINT_STEP_RAD:
                delta *= MAX_JOINT_STEP_RAD / largest
            for index, address in enumerate(self.qpos_addresses):
                lower, upper = self.joint_ranges[index]
                self.data.qpos[address] = min(
                    max(self.data.qpos[address] + delta[index], float(lower)),
                    float(upper),
                )
            self.mujoco.mj_forward(self.model, self.data)

        final_error = float(np.linalg.norm(target_m - self.midpoint()))
        final_tool_z, _ = self._tool_axis_and_jacobian()
        final_tilt_error = abs(TOOL_AXIS_X_TARGET - float(final_tool_z[0]))
        target_qpos = self.data.qpos[self.qpos_addresses].copy()
        self.data.qpos[:] = original_qpos
        self.mujoco.mj_forward(self.model, self.data)
        return target_qpos, final_error, final_tilt_error, iteration + 1


def _move_tip_midpoint(
    mujoco: Any,
    model: Any,
    data: Any,
    controller: _TipMidpointIK,
    actuator_ids: dict[str, int],
    target_m: Any,
    *,
    gripper_rad: float,
    wrist_roll_rad: float,
    steps: int,
    viewer_sync=None,
) -> dict[str, Any]:
    import numpy as np

    target_qpos, ik_error, tilt_error, iterations = controller.solve(
        target_m,
        gripper_rad=gripper_rad,
        wrist_roll_rad=wrist_roll_rad,
    )
    if ik_error > 0.004:
        raise RuntimeError(
            "IK could not reach waypoint: "
            f"position residual {ik_error * 1000:.1f} mm, "
            f"tool-axis x residual {tilt_error:.3f}"
        )
    for name, value in zip(ARM_JOINTS, target_qpos):
        data.ctrl[actuator_ids[name]] = value
    data.ctrl[actuator_ids[WRIST_ROLL_JOINT]] = wrist_roll_rad
    data.ctrl[actuator_ids[GRIPPER_JOINT]] = gripper_rad
    _step_simulation(mujoco, model, data, steps, viewer_sync=viewer_sync)
    mujoco.mj_forward(model, data)
    tracking_error = float(np.linalg.norm(target_m - controller.midpoint()))
    gripper_rotation = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(gripper_rotation, data.xquat[controller.gripper_body_id])
    joint_positions = {}
    for name in (*ARM_JOINTS, WRIST_ROLL_JOINT, GRIPPER_JOINT):
        joint_id = _id(mujoco, model, mujoco.mjtObj.mjOBJ_JOINT, name)
        joint_positions[name] = float(data.qpos[int(model.jnt_qposadr[joint_id])])
    return {
        "target_midpoint_world_m": [float(value) for value in target_m],
        "tool_axis_z_world": [
            float(value) for value in gripper_rotation.reshape(3, 3)[:, 2]
        ],
        "ik_residual_mm": round(ik_error * 1000.0, 3),
        "tool_axis_x_residual": round(tilt_error, 5),
        "tracking_error_mm": round(tracking_error * 1000.0, 3),
        "ik_iterations": iterations,
        "physics_steps": steps,
        "joint_positions_rad": joint_positions,
        "joint_targets_rad": {
            **{
                name: float(value)
                for name, value in zip(ARM_JOINTS, target_qpos, strict=True)
            },
            WRIST_ROLL_JOINT: wrist_roll_rad,
            GRIPPER_JOINT: gripper_rad,
        },
    }


class _ViewerPacer:
    """Synchronize a passive MuJoCo viewer and pace simulation near real time."""

    def __init__(self, handle: Any, data: Any) -> None:
        self.handle = handle
        self.data = data
        self.start_wall = time.perf_counter()
        self.start_simulation = float(data.time)

    def sync(self) -> None:
        if not self.handle.is_running():
            return
        self.handle.sync()
        target_wall = self.start_wall + (float(self.data.time) - self.start_simulation)
        delay = target_wall - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

    def wait_until_closed(self) -> None:
        try:
            while self.handle.is_running():
                self.handle.sync()
                time.sleep(0.02)
        finally:
            self.handle.close()


def _step_simulation(
    mujoco: Any,
    model: Any,
    data: Any,
    steps: int,
    *,
    viewer_sync=None,
) -> None:
    for index in range(steps):
        mujoco.mj_step(model, data)
        if viewer_sync is not None and (index + 1) % 10 == 0:
            viewer_sync()


def _contact_geoms_for_body(mujoco: Any, model: Any, data: Any, body_id: int) -> list[str]:
    names = set()
    for contact in data.contact[: data.ncon]:
        first_body = int(model.geom_bodyid[contact.geom1])
        second_body = int(model.geom_bodyid[contact.geom2])
        if body_id not in (first_body, second_body):
            continue
        other_geom_id = contact.geom2 if first_body == body_id else contact.geom1
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom_id)
        names.add(name or str(other_geom_id))
    return sorted(names)


def run_trial(
    scene_path: Path,
    trial_path: Path,
    *,
    seed: int = 0,
    jitter_mm: float = 1.0,
    transport_clearance_mm: float = TRANSPORT_CLEARANCE_M * 1000.0,
    roboted_wrist_camera: bool = True,
    wrist_roll_rad: float = WRIST_ROLL_RAD,
    gripper_hold_rad: float | None = None,
    target_board_mm: tuple[float, float] | None = None,
    show_viewer: bool = False,
) -> tuple[dict[str, Any], Any, Any]:
    """Run one deterministic simulator-only pick, transport, release, and score."""

    import numpy as np
    import mujoco

    task, template_scene, _ = load_trial(trial_path)
    if gripper_hold_rad is None:
        gripper_hold_rad = (
            CIRCLE_GRIPPER_HOLD_RAD
            if task.target_shape is Shape.CIRCLE
            else DEFAULT_GRIPPER_HOLD_RAD
        )
    if not math.isfinite(gripper_hold_rad) or not -0.175 <= gripper_hold_rad <= 1.745:
        raise ValueError("gripper hold target is outside the SO-101 joint range")
    candidates = tuple(
        item
        for item in template_scene.objects
        if item.shape is task.target_shape and item.color is task.target_color
    )
    if len(candidates) != 1:
        raise ValueError("scripted baseline requires exactly one identified target object")
    target_object = candidates[0]

    mujoco, model, body_names = _compose_model(
        scene_path,
        template_scene,
        seed=seed,
        jitter_limit_mm=jitter_mm,
        roboted_wrist_camera=roboted_wrist_camera,
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    actuator_ids = {
        name: _id(mujoco, model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in (*ARM_JOINTS, WRIST_ROLL_JOINT, GRIPPER_JOINT)
    }
    controller = _TipMidpointIK(mujoco, model, data)
    viewer_pacer = None
    if show_viewer:
        from mujoco import viewer as mujoco_viewer

        viewer_pacer = _ViewerPacer(mujoco_viewer.launch_passive(model, data), data)
    target_body_id = _id(
        mujoco,
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_names[target_object.object_id],
    )

    # Set the known grasp orientation/opening before capturing the settled start.
    data.ctrl[actuator_ids[WRIST_ROLL_JOINT]] = wrist_roll_rad
    data.ctrl[actuator_ids[GRIPPER_JOINT]] = GRIPPER_OPEN_RAD
    _step_simulation(mujoco, model, data, 100, viewer_sync=viewer_pacer.sync if viewer_pacer else None)
    initial_scene = capture_task_scene(mujoco, model, data, template_scene, body_names)
    target_position = data.xpos[target_body_id].copy()
    control_target_height_source = "simulator_target_body"
    if target_board_mm is not None:
        if len(target_board_mm) != 2 or not all(math.isfinite(value) for value in target_board_mm):
            raise ValueError("target_board_mm must contain two finite coordinates")
        target_position[0], target_position[1] = _task_to_world_xy(*target_board_mm)
        target_position[2] = BOARD_TOP_Z_M + OBJECT_HALF_HEIGHT_M
        control_target_height_source = "configured_shape_geometry"
    trace: list[dict[str, Any]] = []

    pregrasp = target_position.copy()
    pregrasp[2] += PREGRASP_HEIGHT_M
    trace.append(
        {
            "stage": "pregrasp",
            **_move_tip_midpoint(
                mujoco,
                model,
                data,
                controller,
                actuator_ids,
                pregrasp,
                gripper_rad=GRIPPER_OPEN_RAD,
                wrist_roll_rad=wrist_roll_rad,
                steps=400,
                viewer_sync=viewer_pacer.sync if viewer_pacer else None,
            ),
        }
    )
    trace[-1]["target_position_world_m"] = [float(value) for value in data.xpos[target_body_id]]
    trace.append(
        {
            "stage": "descend",
            **_move_tip_midpoint(
                mujoco,
                model,
                data,
                controller,
                actuator_ids,
                target_position,
                gripper_rad=GRIPPER_OPEN_RAD,
                wrist_roll_rad=wrist_roll_rad,
                steps=400,
                viewer_sync=viewer_pacer.sync if viewer_pacer else None,
            ),
        }
    )
    trace[-1]["target_position_world_m"] = [float(value) for value in data.xpos[target_body_id]]

    data.ctrl[actuator_ids[GRIPPER_JOINT]] = gripper_hold_rad
    _step_simulation(mujoco, model, data, 400, viewer_sync=viewer_pacer.sync if viewer_pacer else None)
    after_close = data.xpos[target_body_id].copy()
    trace.append(
        {
            "stage": "close",
            "target_position_world_m": [float(value) for value in after_close],
            "target_to_tool_midpoint_mm": round(
                float(np.linalg.norm(after_close - controller.midpoint())) * 1000.0,
                3,
            ),
            "gripper_joint_rad": float(data.qpos[controller.gripper_qpos_address]),
            "target_contact_geoms": _contact_geoms_for_body(
                mujoco, model, data, target_body_id
            ),
        }
    )

    carry_height = transport_clearance_mm / 1000.0
    lift = target_position.copy()
    lift[2] += carry_height
    trace.append(
        {
            "stage": "lift",
            **_move_tip_midpoint(
                mujoco,
                model,
                data,
                controller,
                actuator_ids,
                lift,
                gripper_rad=gripper_hold_rad,
                wrist_roll_rad=wrist_roll_rad,
                steps=600,
                viewer_sync=viewer_pacer.sync if viewer_pacer else None,
            ),
        }
    )
    after_lift = data.xpos[target_body_id].copy()
    trace[-1]["target_position_world_m"] = [float(value) for value in after_lift]
    trace[-1]["target_contact_geoms"] = _contact_geoms_for_body(
        mujoco, model, data, target_body_id
    )
    trace[-1]["target_to_tool_midpoint_mm"] = round(
        float(np.linalg.norm(after_lift - controller.midpoint())) * 1000.0,
        3,
    )

    pocket_x_mm, pocket_y_mm = _target_pocket_center(
        template_scene,
        task.target_shape,
    )
    destination = np.array(
        [
            BOARD_ORIGIN_WORLD_M[0] + pocket_x_mm / 1000.0,
            BOARD_ORIGIN_WORLD_M[1] + pocket_y_mm / 1000.0,
            BOARD_TOP_Z_M + OBJECT_HALF_HEIGHT_M + 0.0002,
        ],
        dtype=float,
    )
    transport = destination.copy()
    transport[2] += carry_height
    trace.append(
        {
            "stage": "transport",
            **_move_tip_midpoint(
                mujoco,
                model,
                data,
                controller,
                actuator_ids,
                transport,
                gripper_rad=gripper_hold_rad,
                wrist_roll_rad=wrist_roll_rad,
                steps=700,
                viewer_sync=viewer_pacer.sync if viewer_pacer else None,
            ),
        }
    )
    trace.append(
        {
            "stage": "place",
            **_move_tip_midpoint(
                mujoco,
                model,
                data,
                controller,
                actuator_ids,
                destination,
                gripper_rad=gripper_hold_rad,
                wrist_roll_rad=wrist_roll_rad,
                steps=600,
                viewer_sync=viewer_pacer.sync if viewer_pacer else None,
            ),
        }
    )
    trace[-1]["target_contact_geoms"] = _contact_geoms_for_body(
        mujoco, model, data, target_body_id
    )
    data.ctrl[actuator_ids[GRIPPER_JOINT]] = GRIPPER_OPEN_RAD
    _step_simulation(mujoco, model, data, 500, viewer_sync=viewer_pacer.sync if viewer_pacer else None)
    final_scene = capture_task_scene(mujoco, model, data, template_scene, body_names)
    trace.append(
        {
            "stage": "release",
            "target_position_world_m": [float(value) for value in data.xpos[target_body_id]],
            "target_contact_geoms": _contact_geoms_for_body(
                mujoco, model, data, target_body_id
            ),
        }
    )
    score = score_simulated_scenes(task, initial_scene, final_scene)

    final_objects = {item.object_id: item for item in final_scene.objects}
    target_final = final_objects[target_object.object_id]
    report = {
        "task_id": task.task_id,
        "mode": "scripted_contact_simulation",
        "evidence": "MuJoCo-only baseline; no learning, perception, or physical robot",
        "episode_eligible": score.is_eligible_trial,
        "mujoco_version": mujoco.__version__,
        "scene": f"{scene_path.parent.name}/{scene_path.name}",
        "roboted_wrist_camera": roboted_wrist_camera,
        "seed": seed,
        "start_jitter_mm_per_axis": jitter_mm,
        "wrist_roll_rad": wrist_roll_rad,
        "gripper_open_rad": GRIPPER_OPEN_RAD,
        "gripper_hold_rad": gripper_hold_rad,
        "transport_clearance_mm": transport_clearance_mm,
        "control_target_source": "camera_detection" if target_board_mm is not None else "simulator_ground_truth",
        "control_target_height_source": control_target_height_source,
        "control_target_board_mm": list(target_board_mm) if target_board_mm is not None else [
            round((float(target_position[0]) - BOARD_ORIGIN_WORLD_M[0]) * 1000.0, 3),
            round((float(target_position[1]) - BOARD_ORIGIN_WORLD_M[1]) * 1000.0, 3),
        ],
        "simulated_seconds": round(float(data.time), 4),
        "grasp_lift_mm": round(float(after_lift[2] - after_close[2]) * 1000.0, 3),
        "score": {
            "status": score.status.value,
            "reasons": [reason.value for reason in score.reasons],
            "target_object_id": score.target_object_id,
            "target_zone_id": score.target_zone_id,
            "target_in_pocket": score.target_in_pocket,
            "non_target_displacements_mm": [
                {"object_id": item.object_id, "distance_mm": round(item.distance_mm, 3)}
                for item in score.non_target_displacements
            ],
            "preservation_tolerance_mm": score.preservation_tolerance_mm,
        },
        "final_target_position_mm": {
            "x": round(target_final.position.x, 3),
            "y": round(target_final.position.y, 3),
        },
        "stage_trace": trace,
    }
    if viewer_pacer is not None:
        viewer_pacer.wait_until_closed()
    return report, model, data


def main(argv: list[str] | None = None) -> int:
    default_trial = Path(__file__).resolve().parents[1] / "examples" / "shape_sorting_trial.json"
    parser = argparse.ArgumentParser(
        description=(
            "Run one deterministic contact-based pick-and-place baseline in "
            "MuJoCo. Simulation only; no physical arm is accessed."
        )
    )
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 Menagerie scene.xml")
    parser.add_argument("--trial", type=Path, default=default_trial, help="task contract JSON")
    parser.add_argument("--seed", type=int, default=0, help="deterministic synthetic reset seed")
    parser.add_argument("--jitter-mm", type=float, default=1.0, help="maximum start jitter per axis")
    parser.add_argument("--wrist-roll-rad", type=float, default=WRIST_ROLL_RAD)
    parser.add_argument(
        "--gripper-hold-rad",
        type=float,
        default=None,
        help="close target; defaults to 0.05 rad for circles and 0 rad otherwise",
    )
    parser.add_argument(
        "--transport-clearance-mm",
        type=float,
        default=TRANSPORT_CLEARANCE_M * 1000.0,
        help="height above board for carrying the target",
    )
    parser.add_argument(
        "--roboted-wrist-camera",
        action="store_true",
        help="compose the integrated wrist mount and placeholder camera sensor",
    )
    parser.add_argument("--viewer", action="store_true", help="open a viewer at the final state")
    args = parser.parse_args(argv)
    if not math.isfinite(args.jitter_mm) or not 0 <= args.jitter_mm <= 10:
        parser.error("--jitter-mm must be finite and between 0 and 10")
    if not math.isfinite(args.transport_clearance_mm) or not 50 <= args.transport_clearance_mm <= 120:
        parser.error("--transport-clearance-mm must be between 50 and 120")
    if not math.isfinite(args.wrist_roll_rad) or not -2.74 <= args.wrist_roll_rad <= 2.84:
        parser.error("--wrist-roll-rad is outside the SO-101 joint range")
    if args.gripper_hold_rad is not None and (
        not math.isfinite(args.gripper_hold_rad)
        or not -0.175 <= args.gripper_hold_rad <= 1.745
    ):
        parser.error("--gripper-hold-rad is outside the SO-101 joint range")

    try:
        report, model, data = run_trial(
            args.scene,
            args.trial,
            seed=args.seed,
            jitter_mm=args.jitter_mm,
            transport_clearance_mm=args.transport_clearance_mm,
            roboted_wrist_camera=args.roboted_wrist_camera,
            wrist_roll_rad=args.wrist_roll_rad,
            gripper_hold_rad=args.gripper_hold_rad,
        )
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.viewer:
        from mujoco import viewer

        viewer.launch(model, data)
    return 0 if report["score"]["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
