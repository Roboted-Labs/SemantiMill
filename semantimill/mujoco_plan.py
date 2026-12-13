"""Execute a saved V2 waypoint plan in the synthetic SO-101 MuJoCo scene.

This is a simulation-only integration path. It consumes Cartesian waypoints,
solves them against the external model, sends direct position-servo targets at
the eight stage boundaries, and records model contacts. It does not access a
camera or a physical robot.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .grasp_planning import GripperState, WaypointStage
from .mujoco_baseline import (
    ARM_JOINTS,
    CIRCLE_GRIPPER_HOLD_RAD,
    DEFAULT_GRIPPER_HOLD_RAD,
    GRIPPER_JOINT,
    WRIST_ROLL_JOINT,
    _TipMidpointIK,
    _id,
    _ViewerPacer,
)
from .mujoco_shapes import (
    _compose_model,
    _object_body_names,
    capture_task_scene,
    score_simulated_scenes,
)
from .shape_evaluate import load_trial
from .shape_sorting import Shape, ShapeColor

EXPECTED_STAGES = tuple(stage.value for stage in WaypointStage)
SYNTHETIC_GRIPPER_OPEN_RAD = 0.4
SYNTHETIC_TRIANGLE_GRIPPER_HOLD_RAD = 0.12
SYNTHETIC_DESCEND_CLEARANCE_MM = 2.0
SYNTHETIC_PLACE_CLEARANCE_MM = 24.0
UPRIGHT_TOLERANCE_DEG = 15.0
PHYSICS_STEPS_BY_STAGE = {
    WaypointStage.PREGRASP: 600,
    WaypointStage.DESCEND: 600,
    WaypointStage.CLOSE: 400,
    WaypointStage.LIFT: 600,
    WaypointStage.TRANSFER: 600,
    WaypointStage.PLACE: 600,
    WaypointStage.RELEASE: 500,
    WaypointStage.RETREAT: 600,
}


def _read_plan(source: Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, Mapping):
        payload = dict(source)
    else:
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read saved V2 plan: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("saved V2 plan must be a JSON object")
    raw_plan = payload.get("plan")
    if not isinstance(raw_plan, dict):
        raise ValueError("saved V2 plan must contain a plan object")
    return raw_plan


def _expected_target(task: Any, template_scene: Any, plan: Mapping[str, Any]):
    try:
        shape = Shape(plan["target_shape"])
        color = ShapeColor(plan["target_color"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("plan must specify supported target_shape and target_color") from exc
    if shape is not task.target_shape or color is not task.target_color:
        raise ValueError("saved V2 plan target identity does not match the simulation task")
    matches = tuple(item for item in template_scene.objects if item.shape is shape and item.color is color)
    if len(matches) != 1:
        raise ValueError("simulation task must contain exactly one object matching the V2 plan")
    return matches[0], shape


def _checked_waypoints(plan: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    raw = plan.get("waypoints")
    if not isinstance(raw, list) or len(raw) != len(EXPECTED_STAGES):
        raise ValueError("plan must contain the complete eight-stage V2 waypoint sequence")
    waypoints = []
    for index, (item, expected_stage) in enumerate(zip(raw, EXPECTED_STAGES, strict=True)):
        if not isinstance(item, dict) or item.get("stage") != expected_stage:
            raise ValueError(f"waypoints[{index}] must be the {expected_stage!r} stage")
        xyz = item.get("contact_center_robot_mm")
        yaw = item.get("jaw_yaw_robot_deg")
        try:
            stage = WaypointStage(expected_stage)
            state = GripperState(item.get("gripper"))
        except ValueError as exc:
            raise ValueError(f"waypoints[{index}] has an unsupported gripper state") from exc
        if not isinstance(xyz, list) or len(xyz) != 3:
            raise ValueError(f"waypoints[{index}].contact_center_robot_mm must contain x, y, z")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in xyz):
            raise ValueError(f"waypoints[{index}] coordinates must be finite numbers")
        if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
            raise ValueError(f"waypoints[{index}].jaw_yaw_robot_deg must be finite")
        waypoints.append(
            {
                "stage": stage,
                "gripper": state,
                "plan_target_m": np.asarray(xyz, dtype=float) / 1000.0,
                "target_m": np.asarray(xyz, dtype=float) / 1000.0,
                "jaw_yaw_deg": float(yaw),
            }
        )
        if stage is WaypointStage.DESCEND:
            waypoints[-1]["target_m"][2] += SYNTHETIC_DESCEND_CLEARANCE_MM / 1000.0
        elif stage in (WaypointStage.PLACE, WaypointStage.RELEASE):
            waypoints[-1]["target_m"][2] += SYNTHETIC_PLACE_CLEARANCE_MM / 1000.0
    return tuple(waypoints)


def _gripper_target(shape: Shape, state: GripperState) -> float:
    if state is GripperState.OPEN:
        return SYNTHETIC_GRIPPER_OPEN_RAD
    if shape is Shape.CIRCLE:
        return CIRCLE_GRIPPER_HOLD_RAD
    if shape is Shape.TRIANGLE:
        return SYNTHETIC_TRIANGLE_GRIPPER_HOLD_RAD
    return DEFAULT_GRIPPER_HOLD_RAD


def _contact_reporter(mujoco: Any, model: Any, object_body_ids: Mapping[str, int], target_id: str):
    object_ids = set(object_body_ids.values())
    board_geom = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "semantimill_board_collision_plate"))
    events: set[tuple[str, str, str]] = set()
    totals = {"target_object_robot_contact": 0, "non_target_object_robot_contact": 0, "robot_board_contact": 0, "robot_self_contact": 0}

    def observe(stage: str, data: Any) -> None:
        for contact in data.contact[: data.ncon]:
            geom_a, geom_b = int(contact.geom1), int(contact.geom2)
            body_a, body_b = int(model.geom_bodyid[geom_a]), int(model.geom_bodyid[geom_b])
            name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_a) or str(geom_a)
            name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_b) or str(geom_b)
            object_a = next((key for key, value in object_body_ids.items() if value == body_a), None)
            object_b = next((key for key, value in object_body_ids.items() if value == body_b), None)

            if board_geom >= 0 and board_geom in (geom_a, geom_b):
                other_body = body_b if geom_a == board_geom else body_a
                if other_body not in object_ids and other_body != 0:
                    totals["robot_board_contact"] += 1
                    pair = tuple(sorted((name_a, name_b)))
                    events.add((stage, "robot_board", f"{pair[0]}|{pair[1]}"))

            if object_a is not None and body_b not in object_ids and body_b != 0:
                kind = "target_object_robot_contact" if object_a == target_id else "non_target_object_robot_contact"
                totals[kind] += 1
                pair = tuple(sorted((name_a, name_b)))
                events.add((stage, kind, f"{pair[0]}|{pair[1]}"))
            elif object_b is not None and body_a not in object_ids and body_a != 0:
                kind = "target_object_robot_contact" if object_b == target_id else "non_target_object_robot_contact"
                totals[kind] += 1
                pair = tuple(sorted((name_a, name_b)))
                events.add((stage, kind, f"{pair[0]}|{pair[1]}"))
            elif body_a not in object_ids and body_b not in object_ids and body_a != 0 and body_b != 0:
                totals["robot_self_contact"] += 1
                pair = tuple(sorted((name_a, name_b)))
                events.add((stage, "robot_self_contact", f"{pair[0]}|{pair[1]}"))

    return observe, totals, events


def _execute_waypoint(
    mujoco: Any,
    model: Any,
    data: Any,
    controller: Any,
    actuator_ids: Mapping[str, int],
    waypoint: Mapping[str, Any],
    shape: Shape,
    target_body_id: int,
    *,
    observe_contacts,
    viewer_sync=None,
) -> dict[str, Any]:
    stage = waypoint["stage"]
    wrist_roll_rad = math.radians(waypoint["jaw_yaw_deg"])
    gripper_rad = _gripper_target(shape, waypoint["gripper"])
    qpos, position_error, tilt_error, iterations = controller.solve(
        waypoint["target_m"],
        gripper_rad=gripper_rad,
        wrist_roll_rad=wrist_roll_rad,
    )
    if position_error > 0.004:
        raise ValueError(
            f"{stage.value} waypoint is unreachable in the model: position residual {position_error * 1000.0:.2f} mm"
        )

    solved_arm_targets = {
        joint: float(value) for joint, value in zip(ARM_JOINTS, qpos, strict=True)
    }
    target_by_joint = {**solved_arm_targets, WRIST_ROLL_JOINT: wrist_roll_rad}
    for joint, target in {**target_by_joint, GRIPPER_JOINT: gripper_rad}.items():
        joint_id = _id(mujoco, model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        lower, upper = (float(value) for value in model.jnt_range[joint_id])
        if not lower <= target <= upper:
            raise ValueError(f"{stage.value} {joint} target falls outside the MuJoCo model range")

    # Each waypoint is a direct position-servo target in this simulation.
    # Close and release change only the gripper, keeping the arm at the
    # contact pose throughout each jaw transition.
    jaw_only_stage = stage in (WaypointStage.CLOSE, WaypointStage.RELEASE)
    if not jaw_only_stage:
        for joint, target in target_by_joint.items():
            data.ctrl[actuator_ids[joint]] = target
    data.ctrl[actuator_ids[GRIPPER_JOINT]] = gripper_rad
    steps = PHYSICS_STEPS_BY_STAGE[stage]
    for physics_step in range(steps):
        mujoco.mj_step(model, data)
        observe_contacts(stage.value, data)
        if viewer_sync is not None and (physics_step + 1) % 10 == 0:
            viewer_sync()

    mujoco.mj_forward(model, data)
    actual_tool_midpoint = controller.midpoint()
    tracking_error = float(np.linalg.norm(waypoint["target_m"] - actual_tool_midpoint))
    target_position = data.xpos[target_body_id].copy()
    target_rotation = data.xmat[target_body_id].reshape(3, 3)
    target_up_axis = target_rotation[:, 2]
    upright_error_deg = math.degrees(
        math.acos(max(-1.0, min(1.0, abs(float(target_up_axis[2])))))
    )
    joint_positions = {}
    for joint in (*ARM_JOINTS, WRIST_ROLL_JOINT, GRIPPER_JOINT):
        joint_id = _id(mujoco, model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        joint_positions[joint] = float(data.qpos[int(model.jnt_qposadr[joint_id])])
    actual_arm_targets = {
        joint: float(data.ctrl[actuator_ids[joint]]) for joint in ARM_JOINTS
    }
    return {
        "stage": stage.value,
        "target_midpoint_world_m": [float(value) for value in waypoint["target_m"]],
        "plan_target_midpoint_world_m": [
            float(value) for value in waypoint["plan_target_m"]
        ],
        "synthetic_place_clearance_mm": (
            SYNTHETIC_PLACE_CLEARANCE_MM
            if stage in (WaypointStage.PLACE, WaypointStage.RELEASE)
            else 0.0
        ),
        "synthetic_descend_clearance_mm": (
            SYNTHETIC_DESCEND_CLEARANCE_MM
            if stage is WaypointStage.DESCEND
            else 0.0
        ),
        "ik_residual_mm": round(float(position_error) * 1000.0, 3),
        "tracking_error_mm": round(tracking_error * 1000.0, 3),
        "tool_tilt_residual": round(float(tilt_error), 5),
        "ik_iterations": int(iterations),
        "joint_target_updates": 0 if jaw_only_stage else 1,
        "physics_steps": steps,
        "gripper_state": waypoint["gripper"].value,
        "actual_joint_positions_rad": joint_positions,
        "commanded_arm_joint_targets_rad": actual_arm_targets,
        "target_body_position_world_mm": [float(value * 1000.0) for value in target_position],
        "target_body_quaternion_wxyz": [
            float(value) for value in data.xquat[target_body_id]
        ],
        "target_up_axis_world": [float(value) for value in target_up_axis],
        "target_upright_error_deg": round(upright_error_deg, 3),
        "actual_tool_midpoint_world_mm": [
            float(value * 1000.0) for value in actual_tool_midpoint
        ],
        "target_to_tool_midpoint_mm": round(
            float(np.linalg.norm(target_position - controller.midpoint())) * 1000.0,
            3,
        ),
    }


def run_plan_trial(
    scene_path: Path,
    trial_path: Path,
    plan_source: Path | Mapping[str, Any],
    *,
    seed: int = 0,
    jitter_mm: float = 1.0,
    roboted_wrist_camera: bool = True,
    show_viewer: bool = False,
) -> tuple[dict[str, Any], Any, Any]:
    """Execute one saved V2 plan through model IK and MuJoCo contact physics."""

    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError("MuJoCo plan execution needs the optional mujoco package") from exc

    raw_plan = _read_plan(plan_source)
    waypoints = _checked_waypoints(raw_plan)
    task, template_scene, _ = load_trial(trial_path)
    target_object, shape = _expected_target(task, template_scene, raw_plan)
    object_body_names = _object_body_names(template_scene)
    mujoco, model, _ = _compose_model(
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
    object_body_ids = {
        object_id: _id(mujoco, model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        for object_id, body_name in object_body_names.items()
    }
    viewer_pacer = None
    if show_viewer:
        from mujoco import viewer

        viewer_pacer = _ViewerPacer(viewer.launch_passive(model, data), data)
    viewer_sync = viewer_pacer.sync if viewer_pacer else None
    observe_contacts, contact_totals, contact_events = _contact_reporter(
        mujoco,
        model,
        object_body_ids,
        target_object.object_id,
    )
    # Open and orient the gripper before capturing the evaluation start state.
    initial_yaw = math.radians(waypoints[0]["jaw_yaw_deg"])
    data.ctrl[actuator_ids[WRIST_ROLL_JOINT]] = initial_yaw
    data.ctrl[actuator_ids[GRIPPER_JOINT]] = _gripper_target(shape, GripperState.OPEN)
    for step in range(100):
        mujoco.mj_step(model, data)
        observe_contacts("settle", data)
        if viewer_sync is not None and (step + 1) % 10 == 0:
            viewer_sync()
    initial_scene = capture_task_scene(mujoco, model, data, template_scene, object_body_names)
    trace = []
    for waypoint in waypoints:
        stage_report = _execute_waypoint(
            mujoco,
            model,
            data,
            controller,
            actuator_ids,
            waypoint,
            shape,
            object_body_ids[target_object.object_id],
            observe_contacts=observe_contacts,
            viewer_sync=viewer_sync,
        )
        trace.append(stage_report)
    for step in range(100):
        mujoco.mj_step(model, data)
        observe_contacts("final_settle", data)
        if viewer_sync is not None and (step + 1) % 10 == 0:
            viewer_sync()
    final_scene = capture_task_scene(mujoco, model, data, template_scene, object_body_names)
    geometric_score = score_simulated_scenes(task, initial_scene, final_scene)
    target_final = next(item for item in final_scene.objects if item.object_id == target_object.object_id)
    final_rotation = data.xmat[object_body_ids[target_object.object_id]].reshape(3, 3)
    final_up_axis = final_rotation[:, 2]
    final_upright_error_deg = math.degrees(
        math.acos(max(-1.0, min(1.0, abs(float(final_up_axis[2])))))
    )
    score_status = geometric_score.status.value
    score_reasons = [reason.value for reason in geometric_score.reasons]
    target_upright = final_upright_error_deg <= UPRIGHT_TOLERANCE_DEG
    if not target_upright:
        if score_status == "success":
            score_status = "failure"
        score_reasons.append("target_not_upright")
    robot_board = contact_totals["robot_board_contact"]
    non_target = contact_totals["non_target_object_robot_contact"]
    self_contact = contact_totals["robot_self_contact"]
    report = {
        "task_id": task.task_id,
        "mode": "saved_v2_plan_mujoco_contact_simulation",
        "status": "simulation_only",
        "evidence": "saved V2 waypoints drove a model-based joint controller and MuJoCo contact dynamics",
        "mujoco_version": mujoco.__version__,
        "seed": seed,
        "start_jitter_mm_per_axis": jitter_mm,
        "target": {
            "plan_object_id": raw_plan.get("target_object_id"),
            "simulation_object_id": target_object.object_id,
            "shape": shape.value,
            "color": task.target_color.value,
        },
        "plan_waypoints": len(waypoints),
        "simulation_gripper_calibration": {
            "open_rad": SYNTHETIC_GRIPPER_OPEN_RAD,
            "closed_rad_by_shape": {
                Shape.CIRCLE.value: CIRCLE_GRIPPER_HOLD_RAD,
                Shape.SQUARE.value: DEFAULT_GRIPPER_HOLD_RAD,
                Shape.TRIANGLE.value: SYNTHETIC_TRIANGLE_GRIPPER_HOLD_RAD,
            },
            "evidence_scope": "tuned for this generic synthetic fixture; not physical robot calibration",
        },
        "synthetic_descend_clearance_mm": SYNTHETIC_DESCEND_CLEARANCE_MM,
        "synthetic_place_clearance_mm": SYNTHETIC_PLACE_CLEARANCE_MM,
        "score": {
            "status": score_status,
            "geometric_status": geometric_score.status.value,
            "reasons": score_reasons,
            "target_in_pocket": geometric_score.target_in_pocket,
            "target_upright": target_upright,
            "target_upright_error_deg": round(final_upright_error_deg, 3),
            "upright_tolerance_deg": UPRIGHT_TOLERANCE_DEG,
            "non_target_displacements_mm": [
                {"object_id": item.object_id, "distance_mm": round(item.distance_mm, 3)}
                for item in geometric_score.non_target_displacements
            ],
        },
        "final_target_position_mm": {
            "x": round(target_final.position.x, 3),
            "y": round(target_final.position.y, 3),
            "z_world_mm": round(float(data.xpos[object_body_ids[target_object.object_id]][2]) * 1000.0, 3),
        },
        "contact_diagnostics": {
            "observations_by_kind": contact_totals,
            "count_semantics": (
                "Each observation counts an active geometry pair once per physics step; "
                "unique_events lists distinct stage and geometry pairs."
            ),
            "unique_events": [
                {"stage": stage, "kind": kind, "geoms": geoms}
                for stage, kind, geoms in sorted(contact_events)
            ],
            "collision_free_in_synthetic_model": not (robot_board or non_target or self_contact),
        },
        "simulated_seconds": round(float(data.time), 4),
        "stage_trace": trace,
        "limitations": [
            "The V2 profile and any camera/arm mapping are synthetic; no physical calibration was used.",
            "MuJoCo's board and objects are generic approximations, not measured RobotEd kit geometry.",
            "The simulator applies model-tuned 2 mm source-descent and 24 mm place/release clearances to account for its board and gripper collision proxies.",
            "A successful score requires the target to finish within 15 degrees of upright; the geometric pocket check alone does not test orientation.",
            "Collision diagnostics cover this model only and do not establish real-world safety.",
            "This simulation used model-space commands and did not access LeRobot or hardware.",
        ],
    }
    if viewer_pacer is not None:
        viewer_pacer.wait_until_closed()
    return report, model, data


def main(argv: list[str] | None = None) -> int:
    default_trial = Path(__file__).resolve().parents[1] / "examples" / "shape_sorting_trial.json"
    parser = argparse.ArgumentParser(
        description=(
            "Execute a saved eight-stage V2 plan in the synthetic SO-101 MuJoCo scene, "
            "then score object placement and report model contacts. Simulation only."
        )
    )
    parser.add_argument("plan", type=Path, help="JSON emitted by semantimill-v2-plan")
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 Menagerie scene.xml")
    parser.add_argument("--trial", type=Path, default=default_trial, help="matching synthetic task JSON")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jitter-mm", type=float, default=1.0)
    parser.add_argument("--no-roboted-wrist-camera", action="store_true", help="use the Menagerie wrist mesh")
    parser.add_argument("--viewer", action="store_true", help="show the simulated plan execution")
    args = parser.parse_args(argv)
    if not math.isfinite(args.jitter_mm) or not 0.0 <= args.jitter_mm <= 10.0:
        parser.error("--jitter-mm must be finite and between 0 and 10")
    try:
        report, _, _ = run_plan_trial(
            args.scene,
            args.trial,
            args.plan,
            seed=args.seed,
            jitter_mm=args.jitter_mm,
            roboted_wrist_camera=not args.no_roboted_wrist_camera,
            show_viewer=args.viewer,
        )
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError, KeyError, StopIteration) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["score"]["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
