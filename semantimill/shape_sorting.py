"""Offline task parsing and scoring for the RobotEd shape-sorting task.

This module accepts an explicit scene snapshot. It does not observe a camera,
identify real objects, plan motions, or control a robot. The supported instruction
grammar is intentionally small and deterministic so the task contract can be
used without a language model or network service.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from math import hypot, isfinite
from numbers import Real

from .evaluation import EvaluationStatus, Point2D, RectZone


class Shape(str, Enum):
    CIRCLE = "circle"
    SQUARE = "square"
    TRIANGLE = "triangle"


class ShapeColor(str, Enum):
    TEAL = "teal"
    ORANGE = "orange"


@dataclass(frozen=True, slots=True)
class CircleZone:
    """A circular pocket region; its boundary counts as inside."""

    zone_id: str
    center: Point2D
    radius_mm: float

    def __post_init__(self) -> None:
        if not isinstance(self.zone_id, str) or not self.zone_id.strip():
            raise ValueError("zone_id must be a non-empty string")
        if not isinstance(self.center, Point2D):
            raise ValueError("center must be a Point2D")
        if isinstance(self.radius_mm, bool) or not isinstance(self.radius_mm, Real):
            raise ValueError("radius_mm must be a finite positive number")
        try:
            valid = isfinite(self.radius_mm) and self.radius_mm > 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("radius_mm must be finite and positive")

    def contains(self, point: Point2D) -> bool:
        return hypot(point.x - self.center.x, point.y - self.center.y) <= self.radius_mm


@dataclass(frozen=True, slots=True)
class TriangleZone:
    """A three-vertex pocket region; edges and vertices count as inside."""

    zone_id: str
    vertices: tuple[Point2D, Point2D, Point2D]

    def __post_init__(self) -> None:
        if not isinstance(self.zone_id, str) or not self.zone_id.strip():
            raise ValueError("zone_id must be a non-empty string")
        vertices = tuple(self.vertices)
        if len(vertices) != 3 or any(not isinstance(point, Point2D) for point in vertices):
            raise ValueError("vertices must contain exactly three Point2D values")
        area_twice = self._cross(vertices[0], vertices[1], vertices[2])
        if not isfinite(area_twice) or area_twice == 0:
            raise ValueError("triangle vertices must enclose a finite positive area")
        object.__setattr__(self, "vertices", vertices)

    @staticmethod
    def _cross(start: Point2D, end: Point2D, point: Point2D) -> float:
        return (end.x - start.x) * (point.y - start.y) - (
            end.y - start.y
        ) * (point.x - start.x)

    def contains(self, point: Point2D) -> bool:
        crosses = tuple(
            self._cross(self.vertices[index], self.vertices[(index + 1) % 3], point)
            for index in range(3)
        )
        return all(value >= 0 for value in crosses) or all(
            value <= 0 for value in crosses
        )


PocketGeometry = CircleZone | RectZone | TriangleZone


class ShapeEvaluationReason(str, Enum):
    TASK_SATISFIED = "task_satisfied"
    TARGET_OUTSIDE_POCKET = "target_outside_pocket"
    NON_TARGET_DISPLACED = "non_target_displaced"
    TARGET_NOT_FOUND = "target_not_found"
    TARGET_AMBIGUOUS = "target_ambiguous"
    TARGET_MISSING_AFTER_TRIAL = "target_missing_after_trial"
    SCENE_OBJECTS_CHANGED = "scene_objects_changed"
    OBJECT_IDENTITY_CHANGED = "object_identity_changed"
    BOARD_GEOMETRY_CHANGED = "board_geometry_changed"
    TARGET_POCKET_MISSING = "target_pocket_missing"


@dataclass(frozen=True, slots=True)
class ShapeObjectPosition:
    """Known identity and planar position for one shape-kit object."""

    object_id: str
    shape: Shape
    color: ShapeColor
    position: Point2D

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id.strip():
            raise ValueError("object_id must be a non-empty string")
        if not isinstance(self.shape, Shape):
            raise ValueError("shape must be a Shape")
        if not isinstance(self.color, ShapeColor):
            raise ValueError("color must be a ShapeColor")
        if not isinstance(self.position, Point2D):
            raise ValueError("position must be a Point2D")


@dataclass(frozen=True, slots=True)
class ShapePocket:
    """A rectangular scoring zone associated with one shape category."""

    shape: Shape
    zone: PocketGeometry

    def __post_init__(self) -> None:
        if not isinstance(self.shape, Shape):
            raise ValueError("shape must be a Shape")
        if not isinstance(self.zone, (CircleZone, RectZone, TriangleZone)):
            raise ValueError("zone must be a CircleZone, RectZone, or TriangleZone")
        expected_zone_type = {
            Shape.CIRCLE: CircleZone,
            Shape.SQUARE: RectZone,
            Shape.TRIANGLE: TriangleZone,
        }[self.shape]
        if not isinstance(self.zone, expected_zone_type):
            raise ValueError(f"{self.shape.value} pockets require {expected_zone_type.__name__}")


@dataclass(frozen=True, slots=True)
class ShapeSortingScene:
    """One scene state: object centers and the board's shape pockets."""

    objects: tuple[ShapeObjectPosition, ...]
    pockets: tuple[ShapePocket, ...]

    def __post_init__(self) -> None:
        objects = tuple(self.objects)
        pockets = tuple(self.pockets)
        if any(not isinstance(item, ShapeObjectPosition) for item in objects):
            raise ValueError("objects must contain ShapeObjectPosition values")
        if any(not isinstance(item, ShapePocket) for item in pockets):
            raise ValueError("pockets must contain ShapePocket values")
        object_ids = [item.object_id for item in objects]
        pocket_shapes = [item.shape for item in pockets]
        zone_ids = [item.zone.zone_id for item in pockets]
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("object ids in a shape scene must be unique")
        if len(pocket_shapes) != len(set(pocket_shapes)):
            raise ValueError("each shape can have only one pocket")
        if len(zone_ids) != len(set(zone_ids)):
            raise ValueError("pocket zone ids in a shape scene must be unique")
        object.__setattr__(self, "objects", objects)
        object.__setattr__(self, "pockets", pockets)


@dataclass(frozen=True, slots=True)
class ShapeSortingTask:
    """A parsed instruction to put a colored shape in its matching pocket."""

    task_id: str
    instruction: str
    target_color: ShapeColor
    target_shape: Shape
    preservation_tolerance_mm: float

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("instruction must be a non-empty string")
        if not isinstance(self.target_color, ShapeColor):
            raise ValueError("target_color must be a ShapeColor")
        if not isinstance(self.target_shape, Shape):
            raise ValueError("target_shape must be a Shape")
        tolerance = self.preservation_tolerance_mm
        if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
            raise ValueError("preservation_tolerance_mm must be a finite number")
        try:
            valid = isfinite(tolerance) and tolerance >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("preservation_tolerance_mm must be finite and non-negative")

    @property
    def target_zone_id(self) -> str:
        return f"{self.target_shape.value}_pocket"


_INSTRUCTION = re.compile(
    r"^\s*(?:please\s+)?(?:move|place|put)\s+(?:the\s+)?"
    r"(?P<color>teal|orange)\s+"
    r"(?P<object_shape>circle|square|triangle)(?:\s+block)?\s+"
    r"(?:in|into|to)\s+(?:the\s+)?"
    r"(?P<pocket_shape>circle|square|triangle)(?:\s+pocket)?"
    r"(?:[.;,]?\s*(?:and\s+)?(?:leave|keep)\s+(?:the\s+)?"
    r"(?:other|remaining)\s+(?:pieces|objects)\s+"
    r"(?:in place|where they are))?[.!]?\s*$",
    re.IGNORECASE,
)


def parse_shape_sorting_instruction(
    task_id: str,
    instruction: str,
    *,
    preservation_tolerance_mm: float,
) -> ShapeSortingTask:
    """Parse the bounded V1 instruction grammar into a structured task.

    Supported examples include ``Move the teal triangle to the triangle pocket``
    and ``Put orange square in square pocket``. An optional clause may say to
    leave the remaining objects in place. Cross-shape destinations, unsupported
    colors, and open-ended language are rejected explicitly.
    """

    if not isinstance(instruction, str):
        raise ValueError("instruction must be a string")
    match = _INSTRUCTION.fullmatch(instruction)
    if match is None:
        raise ValueError(
            "unsupported instruction; use 'Move the teal triangle to the "
            "triangle pocket' with teal/orange and circle/square/triangle"
        )
    object_shape = Shape(match.group("object_shape").lower())
    pocket_shape = Shape(match.group("pocket_shape").lower())
    if object_shape is not pocket_shape:
        raise ValueError("V1 shape sorting requires the matching shape pocket")
    return ShapeSortingTask(
        task_id=task_id,
        instruction=instruction,
        target_color=ShapeColor(match.group("color").lower()),
        target_shape=object_shape,
        preservation_tolerance_mm=preservation_tolerance_mm,
    )


@dataclass(frozen=True, slots=True)
class ObjectDisplacement:
    """Measured center displacement for a protected, non-target object."""

    object_id: str
    distance_mm: float


@dataclass(frozen=True, slots=True)
class ShapeSortingEvaluation:
    """Scoring result for one shape-sorting episode."""

    task_id: str
    status: EvaluationStatus
    reasons: tuple[ShapeEvaluationReason, ...]
    target_object_id: str | None
    target_zone_id: str
    target_in_pocket: bool | None
    non_target_displacements: tuple[ObjectDisplacement, ...]
    preservation_tolerance_mm: float

    @property
    def is_eligible_trial(self) -> bool:
        """Whether this result is a valid policy success or failure."""

        return self.status is not EvaluationStatus.INVALID


def _invalid(
    task: ShapeSortingTask,
    reason: ShapeEvaluationReason,
    *,
    target_object_id: str | None = None,
    target_in_pocket: bool | None = None,
    displacements: tuple[ObjectDisplacement, ...] = (),
) -> ShapeSortingEvaluation:
    return ShapeSortingEvaluation(
        task_id=task.task_id,
        status=EvaluationStatus.INVALID,
        reasons=(reason,),
        target_object_id=target_object_id,
        target_zone_id=task.target_zone_id,
        target_in_pocket=target_in_pocket,
        non_target_displacements=displacements,
        preservation_tolerance_mm=task.preservation_tolerance_mm,
    )


def evaluate_shape_sorting(
    task: ShapeSortingTask,
    initial_scene: ShapeSortingScene,
    final_scene: ShapeSortingScene,
) -> ShapeSortingEvaluation:
    """Score target placement and whether every other object stayed put.

    Object identities and pocket geometry must be supplied independently of the
    policy. A missing/changed object or changed board geometry is ``invalid``;
    a target outside its pocket or displaced non-target is a scored ``failure``.
    Positions and tolerance use millimeters in the board's planar frame.
    """

    if not isinstance(task, ShapeSortingTask):
        raise ValueError("task must be a ShapeSortingTask")
    if not isinstance(initial_scene, ShapeSortingScene):
        raise ValueError("initial_scene must be a ShapeSortingScene")
    if not isinstance(final_scene, ShapeSortingScene):
        raise ValueError("final_scene must be a ShapeSortingScene")

    initial_objects = {item.object_id: item for item in initial_scene.objects}
    final_objects = {item.object_id: item for item in final_scene.objects}
    candidates = tuple(
        item
        for item in initial_scene.objects
        if item.shape is task.target_shape and item.color is task.target_color
    )
    if not candidates:
        return _invalid(task, ShapeEvaluationReason.TARGET_NOT_FOUND)
    if len(candidates) > 1:
        return _invalid(task, ShapeEvaluationReason.TARGET_AMBIGUOUS)

    target = candidates[0]
    if target.object_id not in final_objects:
        return _invalid(
            task,
            ShapeEvaluationReason.TARGET_MISSING_AFTER_TRIAL,
            target_object_id=target.object_id,
        )
    if initial_objects.keys() != final_objects.keys():
        return _invalid(
            task,
            ShapeEvaluationReason.SCENE_OBJECTS_CHANGED,
            target_object_id=target.object_id,
        )

    for object_id, initial_object in initial_objects.items():
        final_object = final_objects[object_id]
        if (initial_object.shape, initial_object.color) != (
            final_object.shape,
            final_object.color,
        ):
            return _invalid(
                task,
                ShapeEvaluationReason.OBJECT_IDENTITY_CHANGED,
                target_object_id=target.object_id,
            )

    initial_pockets = {item.shape: item.zone for item in initial_scene.pockets}
    final_pockets = {item.shape: item.zone for item in final_scene.pockets}
    if initial_pockets != final_pockets:
        return _invalid(
            task,
            ShapeEvaluationReason.BOARD_GEOMETRY_CHANGED,
            target_object_id=target.object_id,
        )
    target_zone = final_pockets.get(task.target_shape)
    if target_zone is None:
        return _invalid(
            task,
            ShapeEvaluationReason.TARGET_POCKET_MISSING,
            target_object_id=target.object_id,
        )

    displacements = tuple(
        ObjectDisplacement(
            object_id=object_id,
            distance_mm=hypot(
                final_objects[object_id].position.x - initial_object.position.x,
                final_objects[object_id].position.y - initial_object.position.y,
            ),
        )
        for object_id, initial_object in initial_objects.items()
        if object_id != target.object_id
        and hypot(
            final_objects[object_id].position.x - initial_object.position.x,
            final_objects[object_id].position.y - initial_object.position.y,
        )
        > task.preservation_tolerance_mm
    )
    target_in_pocket = target_zone.contains(final_objects[target.object_id].position)
    reasons: list[ShapeEvaluationReason] = []
    if not target_in_pocket:
        reasons.append(ShapeEvaluationReason.TARGET_OUTSIDE_POCKET)
    if displacements:
        reasons.append(ShapeEvaluationReason.NON_TARGET_DISPLACED)
    if reasons:
        status = EvaluationStatus.FAILURE
    else:
        status = EvaluationStatus.SUCCESS
        reasons.append(ShapeEvaluationReason.TASK_SATISFIED)

    return ShapeSortingEvaluation(
        task_id=task.task_id,
        status=status,
        reasons=tuple(reasons),
        target_object_id=target.object_id,
        target_zone_id=target_zone.zone_id,
        target_in_pocket=target_in_pocket,
        non_target_displacements=displacements,
        preservation_tolerance_mm=task.preservation_tolerance_mm,
    )
