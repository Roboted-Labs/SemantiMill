"""One simulated cup-task episode: observe, ground, plan, execute, score.

Simulation only. The arm is the MuJoCo SO-101 model; commands go to its
position actuators through the spec's arm jitter (joint offsets, backlash,
gripper-hold offset and actuation delay). No serial port, camera or robot is
opened.

Two observation modes:

- ``perception``: the overhead render goes through
  :func:`semantimill.palette_perception.perceive` with a calibration that
  carries a small seeded calibration error.
- ``oracle``: detections are built from simulator truth, which isolates the
  planner and executor from perception.

Grounding uses :func:`semantimill.grounding.match_referent` and
:func:`~semantimill.grounding.match_destination` on the detections. The scorer
reads simulator truth only after the policy has acted.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .camera_model import PinholeCamera
from .cup_planner import (
    GraspTarget,
    Obstacle,
    PickPlacePlan,
    PlaceTarget,
    PlannerSettings,
    PlanningRefused,
    plan_pick_place,
)
from .grounding import Detection, GroundingRefused, match_destination, match_referent
from .language_task import Colour, parse_task_instruction
from .scene_spec import JOINT_NAMES, TASK_COLOURS, EpisodeSpec, sample_episode
from .shape_sorting import Shape
from .sim_scene import (
    OVERHEAD_CAMERA_NAME,
    WRIST_CAMERA_NAME,
    SceneRenderer,
    SimScene,
    body_pose_mm,
    build_scene,
    camera_from_model,
    settle,
)

ARM_JOINTS = JOINT_NAMES[:4]
TIMESTEP_RAMP_RAD_PER_S = 0.9
GUARDED_DESCENT_STEP_MM = 2.0
GUARDED_DESCENT_FLOOR_MM = -20.0
GUARDED_DESCENT_SETTLE_S = 0.06
STALL_FOLLOWING_ERROR_RAD = 0.03
POSITION_CLEANUP_ITERATIONS = 60
# Joint goals stay this far inside the limits, more than the largest joint
# calibration offset, so a goal plus its offset never runs into a limit.
JOINT_LIMIT_MARGIN_DEG = 3.0
WRIST_LOOK_HEIGHT_MM = 25.0
WRIST_MAX_CORRECTION_MM = 25.0
# Close to the table the gripper shades the target; shaded pieces keep their
# hue and saturation but fall below the overhead camera's brightness floor.
WRIST_MIN_VALUE = 12
WRIST_MIN_AREA_RATIO = 0.7
MIN_MOVE_S = 0.15
SETTLE_S = 0.2
GRIP_S = 1.5
RELEASE_S = 1.0
FINAL_SETTLE_SECONDS = 1.5
IK_TOLERANCE_MM = 4.0
TARGET_MATCH_MM = 12.0
CUP_MATCH_MM = 25.0
DISTURBANCE_TOLERANCE_MM = 10.0
# The arm unfolds at the parked pan angle, outside the workspace, then turns
# to this pose, whose lowest point is about 145 mm above the table, so neither
# move can sweep through a cup. Inverse kinematics starts from here.
READY_POSE_RAD = (0.0, -1.2, 0.3, 1.6, 0.0)
CUP_WALL_ALLOWANCE_MM = 4.0
# The gripper is checked against cups at the joint positions the executor
# commands, so this margin covers the joint calibration error as well.
GRIPPER_CLEARANCE_MARGIN_MM = 6.0
GRIPPER_CHECK_BODIES = ("wrist", "gripper", "moving_jaw_so101_v1")


@dataclass(frozen=True, slots=True)
class Column:
    """A vertical solid cylinder standing on the table (millimetres).

    Cups are checked as columns at their detected position and as tall as the
    tallest supported cup, because the overhead camera cannot measure height.
    """

    xy_mm: tuple[float, float]
    radius_mm: float
    height_mm: float


@dataclass(frozen=True, slots=True)
class CalibrationError:
    """Bounds of the residual error left after camera calibration."""

    position_mm: float = 1.0
    rotation_deg: float = 0.1
    focal_scale: float = 0.003
    principal_point_px: float = 1.0


def calibration_offsets(seed: int, error: CalibrationError | None, *, label: str = "calibration") -> dict[str, Any] | None:
    """Seeded calibration residuals for one camera; ``None`` means a perfect calibration."""

    if error is None:
        return None
    digest = hashlib.sha256(f"semantimill-{label}-1|{seed}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    sym = lambda magnitude: round(rng.uniform(-magnitude, magnitude), 5)  # noqa: E731
    return {
        "position_offset_mm": [sym(error.position_mm) for _ in range(3)],
        "rotation_offset_deg": [sym(error.rotation_deg) for _ in range(3)],
        "focal_length_scale": [1.0 + sym(error.focal_scale) for _ in range(2)],
        "principal_point_offset_px": [sym(error.principal_point_px) for _ in range(2)],
    }


def calibrated_camera(true_camera: PinholeCamera, seed: int, error: CalibrationError | None) -> tuple[PinholeCamera, dict[str, Any]]:
    """The camera model perception receives: the rendered camera plus seeded calibration error."""

    offsets = calibration_offsets(seed, error)
    if offsets is None:
        return true_camera, {"applied": False}
    return true_camera.with_offsets(**offsets), {"applied": True, **offsets}


# Observation -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ObservedObject:
    detection: Detection
    shape: Shape | None
    grasp_axis_deg: float
    grasp_width_mm: float
    enclosing_diameter_mm: float


@dataclass(frozen=True, slots=True)
class Observation:
    objects: tuple[ObservedObject, ...]
    distractors: tuple[ObservedObject, ...]
    cups: tuple[Detection, ...]
    source: str

    def detections(self) -> tuple[Detection, ...]:
        return tuple(item.detection for item in self.objects) + self.cups


def _triangle_axis(yaw_deg: float) -> float:
    return (yaw_deg + 90.0) % 180.0


def oracle_observation(scene: SimScene) -> Observation:
    """Detections built from simulator truth (perfect perception)."""

    objects, distractors = [], []
    for item in scene.spec.objects:
        pose = body_pose_mm(scene, scene.object_bodies[item.object_id])
        if item.shape is Shape.CIRCLE:
            axis, width = 0.0, item.size_mm
        elif item.shape is Shape.SQUARE:
            axis, width = pose["yaw_deg"] % 90.0, item.size_mm
        else:
            axis, width = _triangle_axis(pose["yaw_deg"]), item.size_mm * math.sqrt(3.0) / 2.0
        detection = Detection(
            detection_id=item.object_id,
            label="object",
            bbox_px=(0.0, 0.0, 0.0, 0.0),
            colour=Colour(item.colour) if item.colour in TASK_COLOURS else None,
            shape=item.shape,
            table_xy_mm=(pose["x_mm"], pose["y_mm"]),
            diameter_mm=2.0 * item.footprint_radius_mm,
        )
        observed = ObservedObject(detection, item.shape, axis, width, 2.0 * item.footprint_radius_mm)
        (objects if item.colour in TASK_COLOURS else distractors).append(observed)
    cups = []
    for item in scene.spec.cups:
        pose = body_pose_mm(scene, scene.cup_bodies[item.cup_id])
        cups.append(
            Detection(
                detection_id=item.cup_id,
                label="cup",
                bbox_px=(0.0, 0.0, 0.0, 0.0),
                colour=None,
                shape=None,
                table_xy_mm=(pose["x_mm"], pose["y_mm"]),
                diameter_mm=item.inner_diameter_mm,
            )
        )
    return Observation(tuple(objects), tuple(distractors), tuple(cups), "oracle")


def perception_observation(result: Any) -> Observation:
    convert = lambda item: ObservedObject(  # noqa: E731
        item.detection, item.shape.shape, item.grasp_axis_deg, item.grasp_width_mm, item.enclosing_diameter_mm
    )
    return Observation(
        tuple(convert(item) for item in result.objects),
        tuple(convert(item) for item in result.distractors),
        tuple(item.detection for item in result.cups),
        "palette_perception",
    )


# Execution -------------------------------------------------------------------


def _vertical_tool_ik(mujoco: Any, model: Any, data: Any) -> Any:
    """Tip-midpoint IK that keeps the tool axis vertical in the arm's plane.

    The SO-101 has no joint that tilts the tool sideways, so verticality is
    only asked for along the radial direction from the base. A vertical tool
    keeps the jaw faces vertical whichever way they close.
    """

    import numpy as np

    from .mujoco_baseline import (
        MAX_IK_ITERATIONS,
        MAX_JOINT_STEP_RAD,
        POSITION_IK_TOLERANCE_M,
        TOOL_TILT_TOLERANCE_RAD,
        _TipMidpointIK,
    )

    class VerticalToolIK(_TipMidpointIK):
        def _step(self, delta) -> None:
            for index, address in enumerate(self.qpos_addresses):
                lower, upper = self.joint_ranges[index]
                self.data.qpos[address] = min(max(self.data.qpos[address] + delta[index], float(lower)), float(upper))
            self.mujoco.mj_forward(self.model, self.data)

        def solve(self, target_m, *, gripper_rad: float, wrist_roll_rad: float):
            original_qpos = self.data.qpos.copy()
            self.data.qpos[self.gripper_qpos_address] = gripper_rad
            self.data.qpos[self.roll_qpos_address] = wrist_roll_rad
            self.mujoco.mj_forward(self.model, self.data)
            radial = np.array([target_m[0], target_m[1], 0.0])
            radial /= max(float(np.linalg.norm(radial)), 1e-9)
            iteration = 0
            for iteration in range(MAX_IK_ITERATIONS):
                error = target_m - self.midpoint()
                tool_z, axis_jacobian = self._tool_axis_and_jacobian()
                tilt_error = -float(tool_z @ radial)
                if float(np.linalg.norm(error)) <= POSITION_IK_TOLERANCE_M and abs(tilt_error) <= TOOL_TILT_TOLERANCE_RAD:
                    break
                position_jacobian = self._midpoint_jacobian()[:, self.dof_addresses]
                orientation_row = radial @ axis_jacobian[:, self.dof_addresses]
                damping = 1.0e-5
                pseudoinverse = position_jacobian.T @ np.linalg.solve(
                    position_jacobian @ position_jacobian.T + damping * np.eye(3), np.eye(3)
                )
                nullspace = np.eye(len(self.dof_addresses)) - pseudoinverse @ position_jacobian
                direction = nullspace @ orientation_row
                denominator = float(orientation_row @ direction) + damping
                if float(np.linalg.norm(error)) > POSITION_IK_TOLERANCE_M:
                    delta = pseudoinverse @ error
                else:
                    delta = direction * tilt_error / denominator
                    largest = float(np.max(np.abs(delta)))
                    if largest > 0.02:
                        delta *= 0.02 / largest
                largest = float(np.max(np.abs(delta)))
                if largest > MAX_JOINT_STEP_RAD:
                    delta *= MAX_JOINT_STEP_RAD / largest
                self._step(delta)
            for _ in range(POSITION_CLEANUP_ITERATIONS):
                error = target_m - self.midpoint()
                if float(np.linalg.norm(error)) <= POSITION_IK_TOLERANCE_M:
                    break
                position_jacobian = self._midpoint_jacobian()[:, self.dof_addresses]
                delta = position_jacobian.T @ np.linalg.solve(position_jacobian @ position_jacobian.T + 1.0e-5 * np.eye(3), error)
                largest = float(np.max(np.abs(delta)))
                if largest > MAX_JOINT_STEP_RAD:
                    delta *= MAX_JOINT_STEP_RAD / largest
                self._step(delta)
            final_error = float(np.linalg.norm(target_m - self.midpoint()))
            final_tool_z, _ = self._tool_axis_and_jacobian()
            final_tilt = abs(float(final_tool_z @ radial))
            target_qpos = self.data.qpos[self.qpos_addresses].copy()
            self.data.qpos[:] = original_qpos
            self.mujoco.mj_forward(self.model, self.data)
            return target_qpos, final_error, final_tilt, iteration + 1

    return VerticalToolIK(mujoco, model, data)


class ArmExecutor:
    """Send joint goals to the simulated SO-101 through the spec's arm jitter."""

    def __init__(self, scene: SimScene, *, arm_jitter: bool = True) -> None:
        self.scene = scene
        self.mujoco = scene.mujoco
        self.model = scene.model
        self.data = scene.data
        self.ik = _vertical_tool_ik(self.mujoco, self.model, self.data)
        margin = math.radians(JOINT_LIMIT_MARGIN_DEG)
        self.ik.joint_ranges = [(float(low) + margin, float(high) - margin) for low, high in self.ik.joint_ranges]
        jitter = scene.spec.arm
        scale = 1.0 if arm_jitter else 0.0
        self.offsets = [scale * math.radians(value) for value in jitter.joint_offset_deg]
        self.backlash = [scale * math.radians(value) for value in jitter.backlash_deg]
        self.gripper_hold_offset = scale * jitter.gripper_hold_offset_rad
        self.delay_steps = int(round(scale * jitter.actuation_delay_ms / 1000.0 / self.model.opt.timestep))
        self.actuators = [scene.actuator_id(name) for name in JOINT_NAMES]
        self.qpos_addresses = [scene.joint_qpos_address(name) for name in JOINT_NAMES]
        self.goal = [float(self.data.ctrl[actuator]) for actuator in self.actuators]
        self.effective = list(self.goal)
        self.queue: deque[list[float]] = deque()
        self.jaw_table = self._measure_jaw_gaps()
        self._belief = None
        self._wrist_renderer: SceneRenderer | None = None
        self._gripper_samples = self._sample_gripper_geoms()

    def close(self) -> None:
        if self._wrist_renderer is not None:
            self._wrist_renderer.close()
            self._wrist_renderer = None

    def _posed(self, joints: list[float]) -> Any:
        """Scratch data with the arm placed at ``joints`` by kinematics only."""

        if self._belief is None:
            self._belief = self.mujoco.MjData(self.model)
        belief = self._belief
        belief.qpos[:] = self.data.qpos
        for address, value in zip(self.qpos_addresses, joints, strict=True):
            belief.qpos[address] = value
        self.mujoco.mj_kinematics(self.model, belief)
        return belief

    def _sample_gripper_geoms(self) -> list[tuple[int, Any, float]]:
        """Sample points (geom frame, metres) and a radius for each gripper collision geom."""

        import numpy as np

        model, geom_type = self.model, self.mujoco.mjtGeom
        bodies = {model.body(name).id for name in GRIPPER_CHECK_BODIES}
        grid = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], dtype=float)
        samples = []
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] not in bodies or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            kind, size = model.geom_type[geom], model.geom_size[geom]
            if kind == geom_type.mjGEOM_BOX:
                local, radius = grid * size, 0.0
            elif kind == geom_type.mjGEOM_SPHERE:
                local, radius = np.zeros((1, 3)), float(size[0])
            elif kind == geom_type.mjGEOM_CAPSULE:
                local, radius = np.array([[0.0, 0.0, -size[1]], [0.0, 0.0, size[1]]]), float(size[0])
            elif kind == geom_type.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                local, radius = np.array(model.mesh_vert[start:start + model.mesh_vertnum[mesh]], dtype=float), 0.0
            else:
                local, radius = np.zeros((1, 3)), float(model.geom_rbound[geom])
            samples.append((geom, local, radius))
        return samples

    def gripper_clearance_mm(self, joints: list[float], columns: tuple[Column, ...]) -> float:
        """Smallest gap between the gripper, posed at ``joints``, and any column."""

        import numpy as np

        if not columns:
            return math.inf
        posed = self._posed(joints)
        best = math.inf
        for geom, local, radius in self._gripper_samples:
            points = 1000.0 * (posed.geom_xpos[geom] + local @ posed.geom_xmat[geom].reshape(3, 3).T)
            for column in columns:
                side = np.hypot(points[:, 0] - column.xy_mm[0], points[:, 1] - column.xy_mm[1]) - column.radius_mm
                above = points[:, 2] - column.height_mm
                gap = np.where(above <= 0.0, side, np.hypot(np.maximum(side, 0.0), above)) - 1000.0 * radius
                best = min(best, float(gap.min()))
        return best

    def believed_camera(self, camera_name: str) -> PinholeCamera:
        """A camera on the arm, posed by kinematics at the joint positions the servos report."""

        belief = self._posed(self.reported_joints())
        self.mujoco.mj_comPos(self.model, belief)
        self.mujoco.mj_camlight(self.model, belief)
        return camera_from_model(self.scene, camera_name, data=belief)

    def wrist_rgb(self) -> Any:
        if self._wrist_renderer is None:
            self._wrist_renderer = SceneRenderer(self.scene, WRIST_CAMERA_NAME)
        return self._wrist_renderer.rgb()

    def _tip_positions(self, joints: list[float]) -> tuple[Any, Any]:
        saved = self.data.qpos.copy()
        for address, value in zip(self.qpos_addresses, joints, strict=True):
            self.data.qpos[address] = value
        self.mujoco.mj_forward(self.model, self.data)
        tips = (self.data.geom_xpos[self.ik.tip_geom_ids[0]].copy(), self.data.geom_xpos[self.ik.tip_geom_ids[1]].copy())
        self.data.qpos[:] = saved
        self.mujoco.mj_forward(self.model, self.data)
        return tips

    def _measure_jaw_gaps(self) -> list[tuple[float, float]]:
        """Jaw-tip gap (mm) against gripper angle, from the model's own kinematics."""

        import numpy as np

        low, high = (float(value) for value in self.model.jnt_range[self.ik.gripper_joint_id])
        radius_mm = 1000.0 * float(self.model.geom_size[self.ik.tip_geom_ids[0]][0])
        table = []
        for angle in np.linspace(low, high, 40):
            joints = list(self.goal)
            joints[5] = float(angle)
            first, second = self._tip_positions(joints)
            table.append((float(angle), 1000.0 * float(np.linalg.norm(first - second)) - 2.0 * radius_mm))
        return table

    def gripper_angle_for_gap(self, gap_mm: float) -> float:
        table = self.jaw_table
        if gap_mm <= table[0][1]:
            return table[0][0]
        for (a0, g0), (a1, g1) in zip(table, table[1:]):
            if g0 <= gap_mm <= g1:
                return a0 + (a1 - a0) * (gap_mm - g0) / (g1 - g0)
        return table[-1][0]

    def _physical(self, goal: list[float]) -> list[float]:
        result = []
        for index, value in enumerate(goal):
            half = self.backlash[index] / 2.0
            if value - self.effective[index] > half:
                self.effective[index] = value - half
            elif self.effective[index] - value > half:
                self.effective[index] = value + half
            result.append(self.effective[index] + self.offsets[index])
        return result

    def _apply(self, goal: list[float]) -> None:
        self.queue.append(self._physical(goal))
        command = self.queue[0] if len(self.queue) > self.delay_steps else None
        if len(self.queue) > self.delay_steps:
            self.queue.popleft()
        if command is not None:
            for actuator, value in zip(self.actuators, command, strict=True):
                low, high = self.model.actuator_ctrlrange[actuator]
                self.data.ctrl[actuator] = min(max(value, float(low)), float(high))
        self.mujoco.mj_step(self.model, self.data)

    def steps_for(self, seconds: float) -> int:
        return max(1, int(round(seconds / self.model.opt.timestep)))

    def move_joints(self, goal: list[float], *, settle_s: float = SETTLE_S) -> int:
        start = list(self.goal)
        largest = max(abs(a - b) for a, b in zip(goal, start, strict=True))
        steps = max(self.steps_for(MIN_MOVE_S), int(math.ceil(largest / TIMESTEP_RAMP_RAD_PER_S / self.model.opt.timestep)))
        settle_steps = self.steps_for(settle_s)
        for step in range(1, steps + 1):
            t = step / steps
            self._apply([a + (b - a) * t for a, b in zip(start, goal, strict=True)])
        self.goal = list(goal)
        for _ in range(settle_steps + self.delay_steps):
            self._apply(self.goal)
        return steps + settle_steps + self.delay_steps

    def solve(self, target_mm, roll_rad: float, gripper_rad: float) -> tuple[list[float], float, float]:
        import numpy as np

        target = np.array(target_mm, dtype=float) / 1000.0
        q, residual, tilt, _ = self.ik.solve(target, gripper_rad=gripper_rad, wrist_roll_rad=roll_rad)
        return [float(value) for value in q] + [roll_rad, gripper_rad], residual * 1000.0, tilt

    def jaw_angle_deg(self, joints: list[float]) -> float:
        first, second = self._tip_positions(joints)
        return math.degrees(math.atan2(float(second[1] - first[1]), float(second[0] - first[0]))) % 180.0

    def roll_for_axis(self, target_mm, axis_deg: float, gripper_rad: float, *, start_rad: float | None = None) -> float:
        """Wrist roll that puts the jaw closing line along ``axis_deg`` at the target.

        With ``start_rad`` the roll is refined from there instead, which picks
        the other way round for the same closing line.
        """

        def wrap(value: float) -> float:
            return (value + 90.0) % 180.0 - 90.0

        q0, _, _ = self.solve(target_mm, 0.0, gripper_rad)
        angle0 = self.jaw_angle_deg(q0)
        probe = 0.3
        q1, _, _ = self.solve(target_mm, probe, gripper_rad)
        slope = wrap(self.jaw_angle_deg(q1) - angle0) / math.degrees(probe)
        if abs(slope) < 0.3:
            raise RuntimeError("wrist roll does not turn the jaws at this pose")
        roll = math.radians(wrap(axis_deg - angle0) / slope) if start_rad is None else start_rad
        for _ in range(2):
            q, _, _ = self.solve(target_mm, roll, gripper_rad)
            roll += math.radians(wrap(axis_deg - self.jaw_angle_deg(q)) / slope)
        low, high = (float(value) for value in self.model.jnt_range[self.ik.roll_joint_id])
        if start_rad is None and not low <= roll <= high:
            roll -= math.copysign(math.pi / abs(slope), roll)
        return roll

    def tip_midpoint_mm(self) -> list[float]:
        return [float(value) * 1000.0 for value in self.ik.midpoint()]

    def reported_joints(self) -> list[float]:
        """Joint positions as the servos would report them: offset by the calibration error."""

        return [float(self.data.qpos[address]) - offset for address, offset in zip(self.qpos_addresses, self.offsets, strict=True)]

    def following_error(self) -> float:
        """Largest gap between commanded and reported arm joint positions (radians)."""

        reported = self.reported_joints()
        return max(abs(self.goal[index] - reported[index]) for index in range(4))

    def guarded_descent(self, xy_mm, roll: float, gripper_rad: float, start_z_mm: float) -> float | None:
        """Lower the tool until the servos stall on the table; return the believed touch height."""

        z = start_z_mm
        while z > GUARDED_DESCENT_FLOOR_MM:
            z -= GUARDED_DESCENT_STEP_MM
            joints, residual, _ = self.solve((xy_mm[0], xy_mm[1], z), roll, gripper_rad)
            if residual > IK_TOLERANCE_MM:
                raise RuntimeError(f"IK residual {residual:.1f} mm during guarded descent at z {z:.1f} mm")
            self.move_joints(joints, settle_s=GUARDED_DESCENT_SETTLE_S)
            if self.following_error() > STALL_FOLLOWING_ERROR_RAD:
                return z
        return None


def execute_plan(
    scene: SimScene,
    plan: PickPlacePlan,
    *,
    settings: PlannerSettings,
    track_body: str | None = None,
    arm_jitter: bool = True,
    target_colour: str | None = None,
    wrist_calibration: dict[str, Any] | None = None,
    columns: tuple[Column, ...] = (),
) -> dict[str, Any]:
    """Run a plan on the simulated arm.

    The closing direction and wrist roll are the first, among the plan's
    directions and both ways round, whose descent keeps the whole gripper
    clear of ``columns``. The grasp is closed-loop: a guarded descent finds
    the table under the jaws, and, when ``target_colour`` is given, the wrist
    camera re-locates the target from carry height, before the descent and
    just above the table. The corrections use only what a real arm has:
    reported joint positions, the following error and the wrist image.
    """

    executor = ArmExecutor(scene, arm_jitter=arm_jitter)
    try:
        return _execute(executor, scene, plan, settings, track_body, target_colour, wrist_calibration, columns)
    finally:
        executor.close()


def _choose_roll(executor: ArmExecutor, plan: PickPlacePlan, columns: tuple[Column, ...], open_rad: float) -> tuple[float, float, float]:
    """Closing direction, wrist roll and gripper clearance for the descent."""

    first = plan.waypoints[0].xyz_mm
    descent = [waypoint.xyz_mm for waypoint in plan.waypoints if waypoint.stage in ("pregrasp", "descend")]
    low, high = (float(value) for value in executor.model.jnt_range[executor.ik.roll_joint_id])
    best = None
    for axis in (plan.closing_axis_deg, *plan.alternative_axes_deg):
        try:
            base = executor.roll_for_axis(first, axis, open_rad)
        except RuntimeError:
            continue
        flipped = executor.roll_for_axis(first, axis, open_rad, start_rad=base - math.copysign(math.pi, base))
        for roll in (base, flipped):
            if not low <= roll <= high:
                continue
            clearance = min(executor.gripper_clearance_mm(executor.solve(point, roll, open_rad)[0], columns) for point in descent)
            if clearance >= GRIPPER_CLEARANCE_MARGIN_MM:
                return axis, roll, clearance
            if best is None or clearance > best[2]:
                best = (axis, roll, clearance)
    if best is None:
        raise RuntimeError("wrist roll does not turn the jaws at this pose")
    return best


def _execute(executor, scene, plan, settings, track_body, target_colour, wrist_calibration, columns) -> dict[str, Any]:
    open_rad = executor.gripper_angle_for_gap(plan.open_gap_mm)
    hold_rad = executor.gripper_angle_for_gap(plan.hold_gap_mm) + executor.gripper_hold_offset
    axis, roll, gripper_clearance = _choose_roll(executor, plan, columns, open_rad)
    trace = []

    def tracked() -> dict[str, Any]:
        if track_body is None:
            return {}
        pose = body_pose_mm(scene, track_body)
        return {"object_mm": [round(pose[key], 2) for key in ("x_mm", "y_mm", "z_mm")]}

    def look(xy_mm, plane_z_mm: float, stage: str):
        if target_colour is None:
            return None
        from .palette_perception import locate_colour_blob

        camera = executor.believed_camera(WRIST_CAMERA_NAME)
        if wrist_calibration is not None:
            camera = camera.with_offsets(**wrist_calibration, position_in_camera_frame=True)
        try:
            expected = camera.project((xy_mm[0], xy_mm[1], plane_z_mm))
        except ValueError:
            return None
        blob = locate_colour_blob(executor.wrist_rgb(), target_colour, expected, min_value=WRIST_MIN_VALUE)
        row: dict[str, Any] = {"stage": stage, "expected_px": [round(v, 1) for v in expected]}
        located = None
        if blob is not None:
            try:
                located = camera.intersect_plane(blob.pixel_centroid[0], blob.pixel_centroid[1], plane_z_mm)
            except ValueError:
                located = None
            row["blob_px"] = [round(v, 1) for v in blob.pixel_centroid]
            row["blob_area_px"] = blob.area_px
            # Each look is closer than the last, so the target should not
            # shrink; when it does, something nearer, such as a cup rim, hides
            # part of it and the centroid is biased.
            if blob_areas and blob.area_px < WRIST_MIN_AREA_RATIO * blob_areas[-1]:
                located = None
                row["partly_hidden"] = True
            else:
                blob_areas.append(blob.area_px)
        if located is not None and math.dist(located, xy_mm) > WRIST_MAX_CORRECTION_MM:
            located = None
        row["located_mm"] = [round(v, 2) for v in located] if located is not None else None
        trace.append({**row, **tracked()})
        return located

    blob_areas: list[int] = []

    executor.move_joints([executor.goal[0], *READY_POSE_RAD[1:4], executor.goal[4], executor.goal[5]])
    executor.move_joints([*READY_POSE_RAD[:4], roll, open_rad])
    descend = [index for index, waypoint in enumerate(plan.waypoints) if waypoint.stage == "descend"]
    grasp_index = descend[-1] if descend else None
    shift = (0.0, 0.0)
    # The wrist camera sees mostly the top face, with a little of the near sides.
    object_mid_mm = settings.object_height_mm * 0.8
    for index, waypoint in enumerate(plan.waypoints):
        gripper = open_rad if waypoint.gripper == "open" else hold_rad
        if index == grasp_index:
            start_z = plan.waypoints[index - 1].xyz_mm[2] if index > 0 else waypoint.xyz_mm[2] + 30.0
            xy = (waypoint.xyz_mm[0] + shift[0], waypoint.xyz_mm[1] + shift[1])
            located = look(xy, object_mid_mm, "wrist_look_high")
            if located is not None:
                xy = located
            touch = executor.guarded_descent(xy, roll, open_rad, min(start_z, 30.0))
            if touch is None:
                return {"completed": False, "failure": "guarded descent found no table contact", "trace": trace}
            if target_colour is not None:
                joints, _, _ = executor.solve((xy[0], xy[1], touch + WRIST_LOOK_HEIGHT_MM), roll, open_rad)
                executor.move_joints(joints)
                located = look(xy, touch + object_mid_mm, "wrist_look_low")
                if located is not None:
                    xy = located
            grasp = (xy[0], xy[1], touch + settings.grasp_tip_height_mm)
            joints, residual, tilt = executor.solve(grasp, roll, open_rad)
            executor.move_joints(joints)
            shift = (xy[0] - waypoint.xyz_mm[0], xy[1] - waypoint.xyz_mm[1])
            trace.append({
                "stage": "grasp",
                "believed_touch_z_mm": round(touch, 2),
                "target_mm": [round(v, 2) for v in grasp],
                "tip_mm": [round(v, 2) for v in executor.tip_midpoint_mm()],
                "ik_residual_mm": round(residual, 3),
                **tracked(),
            })
            continue
        if waypoint.stage in ("descend", "lift"):
            waypoint = type(waypoint)(waypoint.stage, (waypoint.xyz_mm[0] + shift[0], waypoint.xyz_mm[1] + shift[1], waypoint.xyz_mm[2]), waypoint.gripper)
        if waypoint.stage == "release":
            executor.move_joints([*executor.goal[:5], open_rad], settle_s=RELEASE_S)
            trace.append({"stage": "release", "tip_mm": [round(v, 2) for v in executor.tip_midpoint_mm()], **tracked()})
            continue
        if waypoint.stage == "close":
            executor.move_joints([*executor.goal[:5], hold_rad], settle_s=GRIP_S)
            trace.append({"stage": "close", "tip_mm": [round(v, 2) for v in executor.tip_midpoint_mm()], **tracked()})
            continue
        joints, residual, tilt = executor.solve(waypoint.xyz_mm, roll, gripper)
        if residual > IK_TOLERANCE_MM:
            return {
                "completed": False,
                "failure": f"IK residual {residual:.1f} mm at {waypoint.stage} {tuple(round(v, 1) for v in waypoint.xyz_mm)}",
                "trace": trace,
            }
        executor.move_joints(joints)
        trace.append({
            "stage": waypoint.stage,
            "target_mm": [round(v, 2) for v in waypoint.xyz_mm],
            "tip_mm": [round(v, 2) for v in executor.tip_midpoint_mm()],
            "ik_residual_mm": round(residual, 3),
            "tool_tilt_residual": round(tilt, 4),
            **tracked(),
        })
        if waypoint.stage == "pregrasp" and target_colour is not None:
            # From carry height the wrist camera sees over cup rims, but a cup
            # beside the target can still hide it; turning the wrist swings the
            # camera around the tool without moving the tool.
            low, high = (float(value) for value in executor.model.jnt_range[executor.ik.roll_joint_id])
            for look_roll in [roll + turn for turn in (0.0, math.pi, -math.pi, math.pi / 2, -math.pi / 2) if low <= roll + turn <= high]:
                if look_roll != roll:
                    executor.move_joints([*joints[:4], look_roll, gripper])
                located = look(waypoint.xyz_mm[:2], object_mid_mm, "wrist_look_carry")
                if located is not None:
                    shift = (located[0] - waypoint.xyz_mm[0], located[1] - waypoint.xyz_mm[1])
                    break
            if executor.goal != joints:
                executor.move_joints(joints)
    retreat = executor.goal[:4]
    executor.move_joints([*READY_POSE_RAD[:4], executor.goal[4], open_rad])
    del retreat
    steps = int(round(FINAL_SETTLE_SECONDS / scene.model.opt.timestep))
    for _ in range(steps):
        scene.mujoco.mj_step(scene.model, scene.data)
    return {
        "completed": True,
        "closing_axis_deg": round(axis, 2),
        "roll_rad": round(roll, 4),
        "gripper_clearance_mm": round(gripper_clearance, 2) if math.isfinite(gripper_clearance) else None,
        "open_rad": round(open_rad, 4),
        "hold_rad": round(hold_rad, 4),
        "trace": trace,
    }


# Scoring ---------------------------------------------------------------------


def score_placement(
    scene: SimScene,
    initial: dict[str, dict[str, float]],
    target_object_id: str,
    cup_id: str,
) -> dict[str, Any]:
    final = {
        **{key: body_pose_mm(scene, body) for key, body in scene.object_bodies.items()},
        **{key: body_pose_mm(scene, body) for key, body in scene.cup_bodies.items()},
    }
    cup = next(item for item in scene.spec.cups if item.cup_id == cup_id)
    target = final[target_object_id]
    cup_pose = final[cup_id]
    radial = math.hypot(target["x_mm"] - cup_pose["x_mm"], target["y_mm"] - cup_pose["y_mm"])
    rim_z = cup_pose["z_mm"] - 0.5 + cup.height_mm
    inside = radial < cup.inner_diameter_mm / 2.0 and target["z_mm"] < rim_z
    disturbed = {}
    for key, pose in final.items():
        if key == target_object_id:
            continue
        moved = math.hypot(pose["x_mm"] - initial[key]["x_mm"], pose["y_mm"] - initial[key]["y_mm"])
        if moved > DISTURBANCE_TOLERANCE_MM:
            disturbed[key] = round(moved, 2)
    return {
        "target_in_cup": inside,
        "target_radial_mm": round(radial, 2),
        "target_z_mm": round(target["z_mm"], 2),
        "cup_rim_z_mm": round(rim_z, 2),
        "disturbed": disturbed,
        "success": inside and not disturbed,
    }


def _nearest(xy, candidates: dict[str, tuple[float, float]], limit: float) -> str | None:
    best = None
    for key, (x, y) in candidates.items():
        distance = math.hypot(xy[0] - x, xy[1] - y)
        if distance <= limit and (best is None or distance < best[0]):
            best = (distance, key)
    return best[1] if best else None


# Episode ---------------------------------------------------------------------


def run_episode(
    seed: int,
    scene_path: Path,
    *,
    mode: str = "perception",
    execute: bool = True,
    calibration_error: CalibrationError | None = CalibrationError(),
    planner_settings: PlannerSettings | None = None,
    perception_config: Any = None,
    save_dir: Path | None = None,
    arm_jitter: bool = True,
    wrist_servo: bool = True,
    observer: Callable[[SimScene], None] | None = None,
) -> dict[str, Any]:
    if mode not in ("perception", "oracle"):
        raise ValueError("mode must be 'perception' or 'oracle'")
    settings = planner_settings if planner_settings is not None else PlannerSettings()
    spec: EpisodeSpec = sample_episode(seed)
    scene = build_scene(spec, scene_path)
    if observer is not None:
        observer(scene)
    settled = settle(scene)
    initial = {
        **{key: body_pose_mm(scene, body) for key, body in scene.object_bodies.items()},
        **{key: body_pose_mm(scene, body) for key, body in scene.cup_bodies.items()},
    }
    record: dict[str, Any] = {
        "seed": seed,
        "split": spec.split.value,
        "spec_digest": spec.digest(),
        "mode": mode,
        "settled": settled,
        "instruction": spec.instruction.text,
        "expected_referent": spec.instruction.expected_referent,
        "expected_destination": spec.instruction.expected_destination,
        "expected_referent_ids": list(spec.instruction.referent_object_ids),
        "expected_cup_ids": list(spec.instruction.destination_cup_ids),
        "referent_pairing_held_out": spec.instruction.referent_pairing_held_out,
        "object_count": len(spec.objects),
        "cup_count": len(spec.cups),
        "arm_jitter": arm_jitter,
    }

    if mode == "perception":
        from .palette_perception import perceive

        with SceneRenderer(scene, OVERHEAD_CAMERA_NAME) as renderer:
            rgb = renderer.rgb()
        camera, calibration = calibrated_camera(camera_from_model(scene, OVERHEAD_CAMERA_NAME), seed, calibration_error)
        record["calibration_error"] = calibration
        result = perceive(rgb, camera, perception_config)
        observation = perception_observation(result)
        if save_dir is not None:
            from .png_io import write_png

            save_dir.mkdir(parents=True, exist_ok=True)
            write_png(save_dir / f"seed_{seed:06d}_overhead.png", rgb)
    else:
        observation = oracle_observation(scene)

    truth_objects = {key: (pose["x_mm"], pose["y_mm"]) for key, pose in initial.items() if key in scene.object_bodies}
    truth_cups = {key: (pose["x_mm"], pose["y_mm"]) for key, pose in initial.items() if key in scene.cup_bodies}
    record["detections"] = [
        {
            "id": item.detection.detection_id,
            "colour": item.detection.colour.value if item.detection.colour else None,
            "shape": item.shape.value if item.shape else None,
            "xy_mm": [round(v, 2) for v in item.detection.table_xy_mm],
            "truth": _nearest(item.detection.table_xy_mm, truth_objects, TARGET_MATCH_MM),
        }
        for item in observation.objects
    ]
    record["distractor_detections"] = len(observation.distractors)
    record["cup_detections"] = [
        {
            "id": item.detection_id,
            "xy_mm": [round(v, 2) for v in item.table_xy_mm],
            "opening_mm": round(item.diameter_mm, 2),
            "truth": _nearest(item.table_xy_mm, truth_cups, CUP_MATCH_MM),
        }
        for item in observation.cups
    ]

    task = parse_task_instruction(spec.instruction.text)
    detections = observation.detections()
    referent = destination = None
    try:
        referent = match_referent(task, detections)
        record["referent_detection"] = referent.detection_id
        record["referent_truth"] = _nearest(referent.table_xy_mm, truth_objects, TARGET_MATCH_MM)
        destination = match_destination(task, detections, referent)
        record["destination_detection"] = destination.detection_id
        record["destination_truth"] = _nearest(destination.table_xy_mm, truth_cups, CUP_MATCH_MM)
    except GroundingRefused as refusal:
        record["refusal"] = {"role": refusal.role, "reason": refusal.reason.value, "message": str(refusal)}

    expected_unique_referent = spec.instruction.expected_referent == "unique"
    if expected_unique_referent:
        if referent is None:
            record["referent_result"] = "refused"
        elif record.get("referent_truth") in spec.instruction.referent_object_ids:
            record["referent_result"] = "correct"
        else:
            record["referent_result"] = "wrong"
    else:
        record["referent_result"] = "correct_refusal" if referent is None else "should_have_refused"

    actionable = expected_unique_referent and spec.instruction.expected_destination == "unique"
    record["actionable"] = actionable
    if destination is None:
        record["outcome"] = "false_refusal" if actionable else "correct_refusal"
        return record
    if not actionable:
        record["outcome"] = "acted_when_should_refuse"
        return record
    if record["referent_result"] != "correct":
        record["outcome"] = "wrong_object"
        return record
    if record.get("destination_truth") not in spec.instruction.destination_cup_ids:
        record["outcome"] = "wrong_cup"
        return record
    if not execute:
        record["outcome"] = "identified"
        return record

    observed = next(item for item in observation.objects if item.detection.detection_id == referent.detection_id)
    obstacles = tuple(
        Obstacle(item.detection.table_xy_mm, item.enclosing_diameter_mm / 2.0)
        for item in (*observation.objects, *observation.distractors)
        if item.detection.detection_id != referent.detection_id
    ) + tuple(Obstacle(item.table_xy_mm, item.diameter_mm / 2.0 + CUP_WALL_ALLOWANCE_MM) for item in observation.cups)
    columns = tuple(
        Column(item.table_xy_mm, item.diameter_mm / 2.0 + CUP_WALL_ALLOWANCE_MM, settings.max_cup_height_mm) for item in observation.cups
    )
    try:
        plan = plan_pick_place(
            GraspTarget(
                referent.table_xy_mm,
                observed.shape,
                observed.grasp_axis_deg,
                observed.grasp_width_mm,
                observed.enclosing_diameter_mm,
            ),
            PlaceTarget(destination.table_xy_mm, destination.diameter_mm),
            obstacles,
            settings,
        )
    except PlanningRefused as refusal:
        record["outcome"] = "plan_refused"
        record["plan_refusal"] = str(refusal)
        return record
    record["plan"] = {
        "closing_axis_deg": round(plan.closing_axis_deg, 2),
        "open_gap_mm": round(plan.open_gap_mm, 2),
        "hold_gap_mm": round(plan.hold_gap_mm, 2),
        "jaw_clearance_mm": round(plan.jaw_clearance_mm, 2),
        "carry_height_mm": plan.carry_height_mm,
    }
    colour = observed.detection.colour.value if wrist_servo and observed.detection.colour is not None else None
    wrist_calibration = calibration_offsets(seed, calibration_error, label="wrist-calibration")
    record["wrist_servo"] = colour is not None
    try:
        execution = execute_plan(
            scene,
            plan,
            settings=settings,
            track_body=scene.object_bodies[record["referent_truth"]],
            arm_jitter=arm_jitter,
            target_colour=colour,
            wrist_calibration=wrist_calibration,
            columns=columns,
        )
    except RuntimeError as exc:
        execution = {"completed": False, "failure": str(exc), "trace": []}
    record["execution"] = {key: value for key, value in execution.items() if key != "trace"}
    record["trace"] = execution["trace"]
    target_id = record["referent_truth"]
    cup_id = record["destination_truth"]
    record["score"] = score_placement(scene, initial, target_id, cup_id)
    record["outcome"] = "success" if execution["completed"] and record["score"]["success"] else "execution_failure"
    if record["outcome"] != "success":
        record["failure_stage"] = diagnose_failure(execution, record["score"])
    return record


def diagnose_failure(execution: dict[str, Any], score: dict[str, Any]) -> str:
    """Name the stage where an executed episode went wrong, from its trace."""

    if not execution.get("completed"):
        return "not_completed"
    heights = {row["stage"]: row.get("object_mm", [0, 0, 0])[2] for row in execution.get("trace", [])}
    lifted = [row.get("object_mm", [0, 0, 0])[2] for row in execution["trace"] if row["stage"] == "lift"]
    carried = [row.get("object_mm", [0, 0, 0])[2] for row in execution["trace"] if row["stage"] == "transport"]
    if not lifted or lifted[-1] < 40.0:
        return "grasp_missed"
    if not carried or min(carried) < 40.0:
        return "dropped_in_transport"
    if not score["target_in_cup"]:
        return "released_outside_cup" if heights.get("release", 0.0) < 40.0 else "stuck_to_gripper"
    return "disturbed_scene"
