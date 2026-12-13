"""Load a portable schema for local camera, board, kit, and robot calibration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from .evaluation import Point2D
from .grasp_planning import (
    BoardToRobotTransform,
    ShapeManipulationProfile,
    WorkspaceBox,
)
from .shape_sorting import Shape, ShapeColor
from .vision_shapes import (
    ColorThreshold,
    HSVBand,
    InventoryEntry,
    PlanarHomography,
    ShapeVisionConfig,
)


@dataclass(frozen=True, slots=True)
class V2Profile:
    vision: ShapeVisionConfig
    manipulation: ShapeManipulationProfile
    image_size_px: tuple[int, int] | None
    profile_name: str


def _mapping(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _vector(value: Any, length: int, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must contain exactly {length} numbers")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise ValueError(f"{name} must contain numbers")
    result = tuple(float(item) for item in value)
    if not all(isfinite(item) for item in result):
        raise ValueError(f"{name} must contain finite numbers")
    return result


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _integer_vector(value: Any, length: int, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must contain exactly {length} integers")
    return tuple(_integer(item, name) for item in value)


def _shape_values(raw: Any, name: str) -> dict[Shape, float]:
    values = _mapping(raw, name)
    try:
        return {Shape(key): _vector([value], 1, name)[0] for key, value in values.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must use circle, square, and triangle keys") from exc


def load_v2_profile(path: Path) -> V2Profile:
    """Read a user-owned JSON profile; no path or device is inferred or opened."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read V2 profile: {exc}") from exc
    root = _mapping(payload, "profile")
    if root.get("schema_version") != 1:
        raise ValueError("profile schema_version must be 1")
    name = root.get("profile_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("profile_name must be a non-empty string")

    camera = _mapping(root.get("camera"), "camera")
    raw_thresholds = _mapping(camera.get("color_thresholds"), "camera.color_thresholds")
    expected_colors = {color.value for color in ShapeColor}
    if set(raw_thresholds) != expected_colors:
        raise ValueError("camera.color_thresholds must define teal and orange exactly once")
    thresholds = []
    for color in ShapeColor:
        raw_bands = raw_thresholds.get(color.value)
        if not isinstance(raw_bands, list):
            raise ValueError(f"camera.color_thresholds.{color.value} must be an array")
        bands = []
        for index, raw_band in enumerate(raw_bands):
            band = _mapping(raw_band, f"camera.color_thresholds.{color.value}[{index}]")
            lower = _integer_vector(band.get("lower"), 3, "HSV lower")
            upper = _integer_vector(band.get("upper"), 3, "HSV upper")
            bands.append(HSVBand(lower, upper))
        thresholds.append(ColorThreshold(color, tuple(bands)))

    raw_plane = _mapping(camera.get("object_plane"), "camera.object_plane")
    homography = PlanarHomography(
        matrix=tuple(tuple(row) for row in raw_plane.get("image_to_board_homography", [])),
        plane_z_mm=_vector([raw_plane["plane_z_mm"]], 1, "camera.object_plane.plane_z_mm")[0],
        max_reprojection_error_mm=_vector(
            [raw_plane["max_reprojection_error_mm"]], 1,
            "camera.object_plane.max_reprojection_error_mm",
        )[0],
    )
    raw_inventory = camera.get("expected_inventory")
    if not isinstance(raw_inventory, list):
        raise ValueError("camera.expected_inventory must be an array")
    inventory_entries = []
    for index, raw_item in enumerate(raw_inventory):
        item = _mapping(raw_item, f"camera.expected_inventory[{index}]")
        try:
            inventory_entries.append(
                InventoryEntry(
                    shape=Shape(item["shape"]),
                    color=ShapeColor(item["color"]),
                    count=_integer(item.get("count", 1), "inventory count"),
                )
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"camera.expected_inventory[{index}] has an invalid shape or color") from exc
    inventory = tuple(inventory_entries)
    vision = ShapeVisionConfig(
        color_thresholds=tuple(thresholds),
        object_plane=homography,
        expected_inventory=inventory,
        min_component_area_px=_integer(camera.get("min_component_area_px", 150), "min_component_area_px"),
        min_confidence=_vector([camera.get("min_confidence", 0.65)], 1, "min_confidence")[0],
        open_kernel_px=_integer(camera.get("open_kernel_px", 3), "open_kernel_px"),
        close_kernel_px=_integer(camera.get("close_kernel_px", 5), "close_kernel_px"),
        polygon_epsilon_ratio=_vector([camera.get("polygon_epsilon_ratio", 0.035)], 1, "polygon_epsilon_ratio")[0],
        circle_circularity_min=_vector([camera.get("circle_circularity_min", 0.82)], 1, "circle_circularity_min")[0],
        max_aspect_ratio=_vector([camera.get("max_aspect_ratio", 1.4)], 1, "max_aspect_ratio")[0],
        border_margin_px=_integer(camera.get("border_margin_px", 2), "border_margin_px"),
    )
    raw_image_size = camera.get("image_size_px")
    image_size = None
    if raw_image_size is not None:
        width, height = _integer_vector(raw_image_size, 2, "camera.image_size_px")
        image_size = (width, height)
        if image_size[0] <= 0 or image_size[1] <= 0:
            raise ValueError("camera.image_size_px values must be positive")

    robot = _mapping(root.get("robot"), "robot")
    transform = BoardToRobotTransform(
        tuple(tuple(row) for row in robot.get("board_to_robot_mm", []))
    )
    raw_workspace = _mapping(robot.get("workspace_mm"), "robot.workspace_mm")
    workspace = WorkspaceBox(
        _vector(raw_workspace.get("min"), 3, "robot.workspace_mm.min"),
        _vector(raw_workspace.get("max"), 3, "robot.workspace_mm.max"),
    )

    kit = _mapping(root.get("kit_geometry"), "kit_geometry")
    grasp_yaw_offsets_raw = kit.get(
        "grasp_yaw_offset_deg",
        {shape.value: 0.0 for shape in Shape},
    )
    target_centers_raw = _mapping(kit.get("target_centers_mm"), "kit_geometry.target_centers_mm")
    try:
        target_centers = {
            Shape(shape): Point2D(*_vector(pair, 2, "kit_geometry.target_centers_mm value"))
            for shape, pair in target_centers_raw.items()
        }
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("kit_geometry.target_centers_mm must map shape to [x, y]") from exc
    motion = _mapping(root.get("motion"), "motion")
    manipulation = ShapeManipulationProfile(
        board_to_robot=transform,
        workspace=workspace,
        target_centers_mm=target_centers,
        object_heights_mm=_shape_values(kit.get("object_heights_mm"), "kit_geometry.object_heights_mm"),
        grasp_center_heights_mm=_shape_values(kit.get("grasp_center_heights_mm"), "kit_geometry.grasp_center_heights_mm"),
        pocket_floor_offsets_mm=_shape_values(kit.get("pocket_floor_offsets_mm"), "kit_geometry.pocket_floor_offsets_mm"),
        target_yaw_deg=_shape_values(kit.get("target_yaw_deg"), "kit_geometry.target_yaw_deg"),
        pregrasp_clearance_mm=_vector([motion["pregrasp_clearance_mm"]], 1, "motion.pregrasp_clearance_mm")[0],
        lift_clearance_mm=_vector([motion["lift_clearance_mm"]], 1, "motion.lift_clearance_mm")[0],
        transport_clearance_mm=_vector([motion["transport_clearance_mm"]], 1, "motion.transport_clearance_mm")[0],
        grasp_yaw_offset_deg=_shape_values(
            grasp_yaw_offsets_raw,
            "kit_geometry.grasp_yaw_offset_deg",
        ),
    )
    return V2Profile(vision=vision, manipulation=manipulation, image_size_px=image_size, profile_name=name)
