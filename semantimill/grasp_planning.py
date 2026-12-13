"""Calibrated, fail-closed waypoints for one known-shape pick-and-place.

The planner produces tool-contact targets, not motor commands. It requires a
measured local kit/robot profile and never connects to or moves a robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import atan2, degrees, isfinite
from typing import Mapping

from .evaluation import Point2D
from .shape_sorting import Shape, ShapeSortingTask
from .vision_shapes import DetectedObject


class GripperState(str, Enum):
    OPEN = "open"
    CLOSED = "closed"


class WaypointStage(str, Enum):
    PREGRASP = "pregrasp"
    DESCEND = "descend"
    CLOSE = "close"
    LIFT = "lift"
    TRANSFER = "transfer"
    PLACE = "place"
    RELEASE = "release"
    RETREAT = "retreat"


@dataclass(frozen=True, slots=True)
class WorkspaceBox:
    minimum_mm: tuple[float, float, float]
    maximum_mm: tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.minimum_mm) != 3 or len(self.maximum_mm) != 3:
            raise ValueError("workspace bounds must each contain x, y, z")
        for low, high in zip(self.minimum_mm, self.maximum_mm, strict=True):
            if not isfinite(low) or not isfinite(high) or low >= high:
                raise ValueError("workspace minimums must be finite and below maximums")

    def contains(self, point_mm: tuple[float, float, float]) -> bool:
        return all(
            low <= value <= high
            for value, low, high in zip(point_mm, self.minimum_mm, self.maximum_mm, strict=True)
        )


@dataclass(frozen=True, slots=True)
class BoardToRobotTransform:
    """Measured upright rigid transform from board coordinates to robot-base mm."""

    matrix: tuple[tuple[float, float, float, float], ...]

    def __post_init__(self) -> None:
        matrix = tuple(tuple(float(value) for value in row) for row in self.matrix)
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError("board_to_robot matrix must be 4 by 4")
        if not all(isfinite(value) for row in matrix for value in row):
            raise ValueError("board_to_robot matrix must contain finite values")
        expected_bottom = (0.0, 0.0, 0.0, 1.0)
        if any(abs(matrix[3][i] - expected_bottom[i]) > 1e-8 for i in range(4)):
            raise ValueError("board_to_robot must be a homogeneous rigid transform")
        rotation = tuple(tuple(matrix[row][column] for column in range(3)) for row in range(3))
        for i in range(3):
            for j in range(3):
                dot = sum(rotation[k][i] * rotation[k][j] for k in range(3))
                if abs(dot - (1.0 if i == j else 0.0)) > 1e-3:
                    raise ValueError("board_to_robot rotation must be orthonormal")
        if abs(rotation[2][0]) > 1e-3 or abs(rotation[2][1]) > 1e-3 or abs(rotation[2][2] - 1.0) > 1e-3:
            raise ValueError("V2 currently requires a level board with robot +Z vertical")
        determinant = (
            rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
            - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
            + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
        )
        if abs(determinant - 1.0) > 1e-3:
            raise ValueError("board_to_robot rotation must be right-handed")
        object.__setattr__(self, "matrix", matrix)

    @property
    def yaw_offset_deg(self) -> float:
        return degrees(atan2(self.matrix[1][0], self.matrix[0][0]))

    def transform(self, point_board_mm: tuple[float, float, float], yaw_board_deg: float) -> tuple[tuple[float, float, float], float]:
        if len(point_board_mm) != 3 or not all(isfinite(value) for value in point_board_mm):
            raise ValueError("board point must contain three finite coordinates")
        if not isfinite(yaw_board_deg):
            raise ValueError("board yaw must be finite")
        x, y, z = point_board_mm
        matrix = self.matrix
        output = tuple(
            matrix[row][0] * x
            + matrix[row][1] * y
            + matrix[row][2] * z
            + matrix[row][3]
            for row in range(3)
        )
        output_yaw = yaw_board_deg + self.yaw_offset_deg
        return output, output_yaw


@dataclass(frozen=True, slots=True)
class ShapeManipulationProfile:
    """Local measured values for one kit variant and one SO-101 installation."""

    board_to_robot: BoardToRobotTransform
    workspace: WorkspaceBox
    target_centers_mm: Mapping[Shape, Point2D]
    object_heights_mm: Mapping[Shape, float]
    grasp_center_heights_mm: Mapping[Shape, float]
    pocket_floor_offsets_mm: Mapping[Shape, float]
    target_yaw_deg: Mapping[Shape, float]
    pregrasp_clearance_mm: float
    lift_clearance_mm: float
    transport_clearance_mm: float
    grasp_yaw_offset_deg: Mapping[Shape, float] | None = None

    def __post_init__(self) -> None:
        required = set(Shape)
        for name, mapping in (
            ("target_centers_mm", self.target_centers_mm),
            ("object_heights_mm", self.object_heights_mm),
            ("grasp_center_heights_mm", self.grasp_center_heights_mm),
            ("pocket_floor_offsets_mm", self.pocket_floor_offsets_mm),
            ("target_yaw_deg", self.target_yaw_deg),
        ):
            if set(mapping) != required:
                raise ValueError(f"{name} must define every supported shape exactly once")
        grasp_yaw_offsets = self.grasp_yaw_offset_deg
        if grasp_yaw_offsets is None:
            grasp_yaw_offsets = {shape: 0.0 for shape in Shape}
            object.__setattr__(self, "grasp_yaw_offset_deg", grasp_yaw_offsets)
        elif set(grasp_yaw_offsets) != required:
            raise ValueError("grasp_yaw_offset_deg must define every supported shape exactly once")
        for shape in Shape:
            center = self.target_centers_mm[shape]
            if not isinstance(center, Point2D):
                raise ValueError("target centers must be Point2D values in board millimetres")
            height = self.object_heights_mm[shape]
            grasp_z = self.grasp_center_heights_mm[shape]
            floor = self.pocket_floor_offsets_mm[shape]
            yaw = self.target_yaw_deg[shape]
            grasp_yaw_offset = grasp_yaw_offsets[shape]
            if not all(isfinite(value) for value in (height, grasp_z, floor, yaw, grasp_yaw_offset)):
                raise ValueError("shape geometry values must be finite")
            if height <= 0 or not 0 < grasp_z < height:
                raise ValueError("object height and grasp-center height are inconsistent")
            if floor > 0:
                raise ValueError("pocket floor offset must be at or below the board top")
        for name, value in (
            ("pregrasp_clearance_mm", self.pregrasp_clearance_mm),
            ("lift_clearance_mm", self.lift_clearance_mm),
            ("transport_clearance_mm", self.transport_clearance_mm),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True, slots=True)
class ContactWaypoint:
    stage: WaypointStage
    contact_center_robot_mm: tuple[float, float, float]
    jaw_yaw_robot_deg: float
    gripper: GripperState


@dataclass(frozen=True, slots=True)
class ShapePickPlacePlan:
    schema_version: int
    task_id: str
    instruction: str
    target_object_id: str
    target_shape: Shape
    target_color: str
    detection_confidence: float
    source_board_mm: tuple[float, float]
    destination_board_mm: tuple[float, float]
    waypoints: tuple[ContactWaypoint, ...]
    execution_status: str = "dry_run_only"


def plan_shape_pick_place(
    task: ShapeSortingTask,
    target: DetectedObject,
    profile: ShapeManipulationProfile,
) -> ShapePickPlacePlan:
    """Create checked contact-center waypoints; no arm or camera I/O occurs."""

    if target.shape is not task.target_shape or target.color.value != task.target_color.value:
        raise ValueError("detected target does not match the requested shape and color")
    if not 0 <= target.confidence <= 1 or not isfinite(target.confidence):
        raise ValueError("target confidence must be finite and normalized")
    if len(target.board_center_mm) != 2 or not all(isfinite(value) for value in target.board_center_mm):
        raise ValueError("detected board center must contain two finite coordinates")

    shape = task.target_shape
    height = profile.object_heights_mm[shape]
    grasp_z = profile.grasp_center_heights_mm[shape]
    pocket_floor = profile.pocket_floor_offsets_mm[shape]
    source_yaw = target.orientation_deg or 0.0
    if shape is Shape.CIRCLE:
        source_yaw = profile.grasp_yaw_offset_deg[shape]
    elif shape is Shape.SQUARE:
        source_yaw = (
            source_yaw + profile.grasp_yaw_offset_deg[shape] + 45.0
        ) % 90.0 - 45.0
    else:
        # A triangle's detected orientation is equivalent every 120 degrees,
        # while the two gripper jaws define an undirected axis (180 degrees).
        # The combined grasp symmetry is therefore 60 degrees.
        source_yaw = (
            source_yaw + profile.grasp_yaw_offset_deg[shape] + 30.0
        ) % 60.0 - 30.0
    destination_yaw = profile.target_yaw_deg[shape]
    source_x, source_y = target.board_center_mm
    destination = profile.target_centers_mm[shape]

    board_waypoints = (
        (WaypointStage.PREGRASP, source_x, source_y, height + profile.pregrasp_clearance_mm, source_yaw, GripperState.OPEN),
        (WaypointStage.DESCEND, source_x, source_y, grasp_z, source_yaw, GripperState.OPEN),
        (WaypointStage.CLOSE, source_x, source_y, grasp_z, source_yaw, GripperState.CLOSED),
        (WaypointStage.LIFT, source_x, source_y, height + profile.lift_clearance_mm, source_yaw, GripperState.CLOSED),
        (WaypointStage.TRANSFER, destination.x, destination.y, height + profile.transport_clearance_mm, destination_yaw, GripperState.CLOSED),
        (WaypointStage.PLACE, destination.x, destination.y, pocket_floor + height / 2.0, destination_yaw, GripperState.CLOSED),
        (WaypointStage.RELEASE, destination.x, destination.y, pocket_floor + height / 2.0, destination_yaw, GripperState.OPEN),
        (WaypointStage.RETREAT, destination.x, destination.y, height + profile.pregrasp_clearance_mm, destination_yaw, GripperState.OPEN),
    )

    waypoints = []
    for stage, x, y, z, yaw, gripper in board_waypoints:
        robot_position, robot_yaw = profile.board_to_robot.transform((x, y, z), yaw)
        if not profile.workspace.contains(robot_position):
            raise ValueError(
                f"{stage.value} contact center {robot_position!r} is outside the measured robot workspace"
            )
        waypoints.append(ContactWaypoint(stage, robot_position, robot_yaw, gripper))

    return ShapePickPlacePlan(
        schema_version=1,
        task_id=task.task_id,
        instruction=task.instruction,
        target_object_id=target.object_id,
        target_shape=shape,
        target_color=task.target_color.value,
        detection_confidence=target.confidence,
        source_board_mm=target.board_center_mm,
        destination_board_mm=(destination.x, destination.y),
        waypoints=tuple(waypoints),
    )
