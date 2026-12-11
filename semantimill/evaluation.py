"""Deterministic placement scoring over an explicit ground-truth snapshot.

This module does not perceive objects, interpret instructions, plan motions, or
control a robot. Callers are responsible for sourcing the snapshot independently
from the policy being evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Real


def _require_label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_finite(value: Real, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite real number")


@dataclass(frozen=True, slots=True)
class Point2D:
    """A planar point in a caller-defined coordinate frame."""

    x: float
    y: float

    def __post_init__(self) -> None:
        _require_finite(self.x, "x")
        _require_finite(self.y, "y")


@dataclass(frozen=True, slots=True)
class RectZone:
    """An axis-aligned rectangular target zone; all four edges are included."""

    zone_id: str
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def __post_init__(self) -> None:
        _require_label(self.zone_id, "zone_id")
        for name in ("min_x", "min_y", "max_x", "max_y"):
            _require_finite(getattr(self, name), name)
        if self.min_x >= self.max_x or self.min_y >= self.max_y:
            raise ValueError("zone bounds must have positive width and height")

    def contains(self, point: Point2D) -> bool:
        """Return whether ``point`` is inside this zone, including its edges."""

        return (
            self.min_x <= point.x <= self.max_x
            and self.min_y <= point.y <= self.max_y
        )


@dataclass(frozen=True, slots=True)
class ObjectPosition:
    """The ground-truth planar position of one identified object."""

    object_id: str
    position: Point2D

    def __post_init__(self) -> None:
        _require_label(self.object_id, "object_id")
        if not isinstance(self.position, Point2D):
            raise ValueError("position must be a Point2D")


@dataclass(frozen=True, slots=True)
class PlacementTask:
    """A placement objective with an instruction retained as unparsed context."""

    task_id: str
    instruction: str
    object_id: str
    target_zone_id: str

    def __post_init__(self) -> None:
        _require_label(self.task_id, "task_id")
        _require_label(self.instruction, "instruction")
        _require_label(self.object_id, "object_id")
        _require_label(self.target_zone_id, "target_zone_id")


@dataclass(frozen=True, slots=True)
class SceneSnapshot:
    """Immutable object positions and target zones for one scoring event."""

    objects: tuple[ObjectPosition, ...]
    zones: tuple[RectZone, ...]

    def __post_init__(self) -> None:
        objects = tuple(self.objects)
        zones = tuple(self.zones)
        if any(not isinstance(item, ObjectPosition) for item in objects):
            raise ValueError("objects must contain ObjectPosition values")
        if any(not isinstance(item, RectZone) for item in zones):
            raise ValueError("zones must contain RectZone values")
        object_ids = [item.object_id for item in objects]
        zone_ids = [item.zone_id for item in zones]
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("object ids in a scene snapshot must be unique")
        if len(zone_ids) != len(set(zone_ids)):
            raise ValueError("zone ids in a scene snapshot must be unique")
        object.__setattr__(self, "objects", objects)
        object.__setattr__(self, "zones", zones)


class EvaluationStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    INVALID = "invalid"


class EvaluationReason(str, Enum):
    OBJECT_IN_TARGET_ZONE = "object_in_target_zone"
    OBJECT_OUTSIDE_TARGET_ZONE = "object_outside_target_zone"
    OBJECT_MISSING = "object_missing"
    TARGET_ZONE_MISSING = "target_zone_missing"


@dataclass(frozen=True, slots=True)
class PlacementEvaluation:
    """A placement outcome; invalid inputs are excluded from success rates."""

    task_id: str
    object_id: str
    target_zone_id: str
    status: EvaluationStatus
    reason: EvaluationReason
    position: Point2D | None

    @property
    def is_eligible_trial(self) -> bool:
        """Whether this result is a scored success or failure."""

        return self.status is not EvaluationStatus.INVALID


def evaluate_placement(
    task: PlacementTask,
    scene: SceneSnapshot,
) -> PlacementEvaluation:
    """Score whether the task's object lies inside its target rectangle.

    The instruction is deliberately not interpreted here. A missing object or
    target zone produces an ``invalid`` result rather than a task failure, so a
    caller cannot silently count malformed scoring inputs as policy failures.
    """

    if not isinstance(task, PlacementTask):
        raise ValueError("task must be a PlacementTask")
    if not isinstance(scene, SceneSnapshot):
        raise ValueError("scene must be a SceneSnapshot")

    objects = {item.object_id: item for item in scene.objects}
    zones = {item.zone_id: item for item in scene.zones}
    obj = objects.get(task.object_id)
    if obj is None:
        return PlacementEvaluation(
            task_id=task.task_id,
            object_id=task.object_id,
            target_zone_id=task.target_zone_id,
            status=EvaluationStatus.INVALID,
            reason=EvaluationReason.OBJECT_MISSING,
            position=None,
        )

    zone = zones.get(task.target_zone_id)
    if zone is None:
        return PlacementEvaluation(
            task_id=task.task_id,
            object_id=task.object_id,
            target_zone_id=task.target_zone_id,
            status=EvaluationStatus.INVALID,
            reason=EvaluationReason.TARGET_ZONE_MISSING,
            position=obj.position,
        )

    if zone.contains(obj.position):
        return PlacementEvaluation(
            task_id=task.task_id,
            object_id=task.object_id,
            target_zone_id=task.target_zone_id,
            status=EvaluationStatus.SUCCESS,
            reason=EvaluationReason.OBJECT_IN_TARGET_ZONE,
            position=obj.position,
        )

    return PlacementEvaluation(
        task_id=task.task_id,
        object_id=task.object_id,
        target_zone_id=task.target_zone_id,
        status=EvaluationStatus.FAILURE,
        reason=EvaluationReason.OBJECT_OUTSIDE_TARGET_ZONE,
        position=obj.position,
    )
