"""Geometry-derived pick-and-place plan for the cup task.

Standard library only. The plan is a list of tool-centre waypoints in the
table frame (millimetres) with a jaw closing direction and jaw gaps; turning
it into joint commands is the job of a robot- or simulator-specific
executor. Nothing here moves a robot.

The grasp comes from measured geometry, not per-shape constants: the jaws
close across the footprint's short axis, open to the measured width plus a
clearance, and the shape's symmetry gives the alternative closing directions
(any for a circle, every 90 degrees for a square, every 60 for a triangle).
The direction with the most room between the open jaws and neighbouring
items is chosen; the others with enough room are kept, in order, as
alternatives for an executor that can check the whole gripper.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, radians, sin

from .shape_sorting import Shape

Point = tuple[float, float]


class PlanningRefused(ValueError):
    """Raised when no safe plan exists for the observed geometry."""


@dataclass(frozen=True, slots=True)
class GraspTarget:
    xy_mm: Point
    shape: Shape
    grasp_axis_deg: float
    grasp_width_mm: float
    enclosing_diameter_mm: float


@dataclass(frozen=True, slots=True)
class PlaceTarget:
    xy_mm: Point
    opening_mm: float


@dataclass(frozen=True, slots=True)
class Obstacle:
    xy_mm: Point
    radius_mm: float


@dataclass(frozen=True, slots=True)
class PlannerSettings:
    open_clearance_mm: float = 24.0
    squeeze_mm: float = 10.0
    finger_half_width_mm: float = 6.0
    max_open_gap_mm: float = 80.0
    min_hold_gap_mm: float = 0.0
    object_height_mm: float = 12.0
    # Jaw tips go this far above the table so that the jaw pads, not just the
    # tips, close on low pieces.
    grasp_tip_height_mm: float = 5.0
    max_cup_height_mm: float = 110.0
    rim_clearance_mm: float = 12.0
    transport_step_mm: float = 30.0
    min_jaw_clearance_mm: float = 0.0
    reach_x_mm: tuple[float, float] = (140.0, 400.0)
    reach_y_mm: tuple[float, float] = (-200.0, 200.0)

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            values = value if isinstance(value, tuple) else (value,)
            if not all(isinstance(item, (int, float)) and isfinite(item) for item in values):
                raise ValueError(f"{name} must be finite")

    @property
    def carry_height_mm(self) -> float:
        """Tool height that keeps a held object's base above the tallest supported cup."""

        return self.max_cup_height_mm + self.grasp_tip_height_mm + self.rim_clearance_mm


@dataclass(frozen=True, slots=True)
class Waypoint:
    stage: str
    xyz_mm: tuple[float, float, float]
    gripper: str  # "open" or "hold"


@dataclass(frozen=True, slots=True)
class PickPlacePlan:
    waypoints: tuple[Waypoint, ...]
    closing_axis_deg: float
    open_gap_mm: float
    hold_gap_mm: float
    jaw_clearance_mm: float
    carry_height_mm: float
    # Other closing directions with enough jaw clearance, best first.
    alternative_axes_deg: tuple[float, ...] = ()


def candidate_axes(shape: Shape, axis_deg: float) -> list[float]:
    """Closing directions (degrees, modulo 180) allowed by the shape's symmetry."""

    if shape is Shape.CIRCLE:
        return [float(step) for step in range(0, 180, 15)]
    if shape is Shape.SQUARE:
        return [axis_deg % 180.0, (axis_deg + 90.0) % 180.0]
    if shape is Shape.TRIANGLE:
        return [(axis_deg + offset) % 180.0 for offset in (0.0, 60.0, 120.0)]
    raise PlanningRefused(f"unsupported shape {shape!r}")


def jaw_clearance(centre: Point, axis_deg: float, open_gap_mm: float, obstacles, finger_half_width_mm: float) -> float:
    """Smallest gap between either open finger and any obstacle footprint."""

    direction = (cos(radians(axis_deg)), sin(radians(axis_deg)))
    reach = open_gap_mm / 2.0 + finger_half_width_mm
    fingers = [
        (centre[0] + sign * reach * direction[0], centre[1] + sign * reach * direction[1]) for sign in (-1.0, 1.0)
    ]
    best = float("inf")
    for obstacle in obstacles:
        for finger in fingers:
            gap = hypot(finger[0] - obstacle.xy_mm[0], finger[1] - obstacle.xy_mm[1]) - obstacle.radius_mm - finger_half_width_mm
            best = min(best, gap)
    return best


def _line(stage: str, start, end, step_mm: float, gripper: str) -> list[Waypoint]:
    length = hypot(end[0] - start[0], end[1] - start[1], end[2] - start[2])
    count = max(1, int(length // step_mm) + (1 if length % step_mm > 1e-6 else 0))
    points = []
    for index in range(1, count + 1):
        t = index / count
        points.append(
            Waypoint(stage, tuple(start[i] + (end[i] - start[i]) * t for i in range(3)), gripper)  # type: ignore[arg-type]
        )
    return points


def plan_pick_place(
    target: GraspTarget,
    place: PlaceTarget,
    obstacles: tuple[Obstacle, ...] = (),
    settings: PlannerSettings | None = None,
) -> PickPlacePlan:
    settings = settings if settings is not None else PlannerSettings()
    for name, point in (("object", target.xy_mm), ("cup", place.xy_mm)):
        x, y = point
        if not (settings.reach_x_mm[0] <= x <= settings.reach_x_mm[1] and settings.reach_y_mm[0] <= y <= settings.reach_y_mm[1]):
            raise PlanningRefused(f"{name} at ({x:.1f}, {y:.1f}) mm is outside the planned reach")
    if not target.grasp_width_mm > 0:
        raise PlanningRefused("grasp width must be positive")
    if target.enclosing_diameter_mm >= place.opening_mm:
        raise PlanningRefused(
            f"object ({target.enclosing_diameter_mm:.1f} mm) does not fit the cup opening ({place.opening_mm:.1f} mm)"
        )
    open_gap = target.grasp_width_mm + settings.open_clearance_mm
    if open_gap > settings.max_open_gap_mm:
        raise PlanningRefused(f"object needs a {open_gap:.1f} mm opening; the gripper allows {settings.max_open_gap_mm:.1f} mm")
    hold_gap = max(settings.min_hold_gap_mm, target.grasp_width_mm - settings.squeeze_mm)
    scored = sorted(
        (
            (jaw_clearance(target.xy_mm, axis, open_gap, obstacles, settings.finger_half_width_mm), -abs(((axis + 90.0) % 180.0) - 90.0), axis)
            for axis in candidate_axes(target.shape, target.grasp_axis_deg)
        ),
        reverse=True,
    )
    clearance, _, axis = scored[0]
    if clearance < settings.min_jaw_clearance_mm:
        raise PlanningRefused(f"open jaws would come within {clearance:.1f} mm of a neighbouring item")

    grasp_z = settings.grasp_tip_height_mm
    carry_z = settings.carry_height_mm
    x, y = target.xy_mm
    cx, cy = place.xy_mm
    # The tool arrives at carry height so the approach cannot sweep through a cup.
    pregrasp = (x, y, carry_z)
    grasp = (x, y, grasp_z)
    lift = (x, y, carry_z)
    above_cup = (cx, cy, carry_z)
    waypoints = [Waypoint("pregrasp", pregrasp, "open")]
    waypoints += _line("descend", pregrasp, grasp, settings.transport_step_mm, "open")
    waypoints.append(Waypoint("close", grasp, "hold"))
    waypoints += _line("lift", grasp, lift, settings.transport_step_mm, "hold")
    waypoints += _line("transport", lift, above_cup, settings.transport_step_mm, "hold")
    waypoints.append(Waypoint("release", above_cup, "open"))
    return PickPlacePlan(
        waypoints=tuple(waypoints),
        closing_axis_deg=axis,
        open_gap_mm=open_gap,
        hold_gap_mm=hold_gap,
        jaw_clearance_mm=clearance,
        carry_height_mm=carry_z,
        alternative_axes_deg=tuple(item[2] for item in scored[1:] if item[0] >= settings.min_jaw_clearance_mm),
    )
